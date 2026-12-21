"""M14.3–M14.5 — the list channel offline: step relation, bounded oracles, CoReach.

Each is the list-channel twin of an existing differential (M6, M7, M8), over generated list
policies (`list_policy_generator`), at every configuration (`list_configurations`): every
subset of the ordinary registers, every fill level of every list, every content with
distinct elements, every automaton state. Finite sorts, so the explicit oracle is exact.
"""

from __future__ import annotations

import pytest
from src.automata.compile import compile_policy
from src.offlineProcessor.baseline import SymbolicOracle, replays_to_end
from src.offlineProcessor.list_baseline import ListExplicitOracle, list_configurations
from src.offlineProcessor.list_step_relation import ListStepRelation
from src.offlineProcessor.symbolic import Z3Steps, check
from src.onlineProcessor.concrete_step import concrete_step
from src.parser.parse import parse
from src.parser.typecheck import check as typecheck
from tests.list_policy_generator import generate, seeds


def setup(seed: int):
    policy = typecheck(parse(generate(seed)))
    dfa = compile_policy(policy).dfa
    return policy, dfa, ListStepRelation(policy, dfa), ListExplicitOracle(policy, dfa)


# --- M14.3: the step relation ------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_symbolic_and_concrete_steps_agree(seed):
    """For every configuration and every (q', B'): the relation is satisfiable exactly when
    some concrete event makes that move — including which slot, if any, it fills."""
    _, _, relation, oracle = setup(seed)
    steps = Z3Steps(relation)
    for state in list_configurations(oracle):
        concrete = set()
        for event in oracle.events(state):
            result = concrete_step(state, event, oracle.ctx)
            if result.accepted:
                concrete.add((result.state.q, result.state.bound))
        symbolic = set()
        for after in (state.bound, *relation.upward(state.bound)):
            for target in relation.targets(state.q):
                expr = steps.instantiate(
                    steps.step(state.bound, after, state.q, target, "t"), state.store.values)
                if check(expr)[0] == "SAT":
                    symbolic.add((target, after))
        assert symbolic == concrete, (seed, str(state))


def test_masks_are_prefix_filled_and_largest_first():
    _, _, relation, _ = setup(10)
    for mask in relation.masks:
        for name, (_, capacity) in relation.lists.items():
            n = relation.fill(mask, name)
            assert all(f"{name}#{i}" not in mask for i in range(n, capacity))
    sizes = [len(m) for m in relation.masks]
    assert sizes == sorted(sizes, reverse=True)


def test_every_step_only_moves_up():
    _, _, relation, _ = setup(19)
    for mask in relation.masks:
        for after in relation.upward(mask):
            assert mask < after and after in relation.masks


# --- M14.4: the bounded oracles -----------------------------------------------------------


@pytest.mark.parametrize("seed", seeds(30, every=5))
def test_the_two_oracles_agree(seed):
    _, _, relation, explicit = setup(seed)
    symbolic = SymbolicOracle(relation)
    for state in list_configurations(explicit):
        a = explicit.check(state)
        b = symbolic.check(state, with_witness=False)
        assert a.status == b.status, (seed, str(state))
        if a.is_sat:
            assert replays_to_end(state, a.witness, explicit.ctx)


@pytest.mark.parametrize("seed", range(0, 30, 6))
def test_symbolic_witnesses_replay(seed):
    _, _, relation, explicit = setup(seed)
    symbolic = SymbolicOracle(relation)
    for state in list_configurations(explicit)[:80]:
        result = symbolic.check(state)
        if result.is_sat:
            assert replays_to_end(state, result.witness, explicit.ctx), (seed, str(state))


# --- M14.5: CoReach on the list channel ---------------------------------------------------


@pytest.mark.parametrize("seed", seeds(30, every=3))
def test_coreach_agrees_with_both_oracles_everywhere(seed):
    from src.offlineProcessor.list_coreach import compute_list_coreach
    _, _, relation, explicit = setup(seed)
    table = compute_list_coreach(relation)
    symbolic = SymbolicOracle(relation)
    assert explicit.exact
    for state in list_configurations(explicit):
        entry = table.query(state.q, state.store.values, state.slice_id)
        e = explicit.check(state)
        s = symbolic.check(state, with_witness=False)
        assert entry == e.status == s.status, (seed, str(state), entry, e.status, s.status)


@pytest.mark.parametrize("seed", range(0, 30, 7))
def test_optimised_equals_unoptimised(seed):
    from src.offlineProcessor.list_coreach import compute_list_coreach
    _, _, relation, explicit = setup(seed)
    fast = compute_list_coreach(relation)
    slow = compute_list_coreach(ListStepRelation(relation.policy, relation.dfa),
                                optimize=False, reduce=False)
    for state in list_configurations(explicit):
        assert fast.query(state.q, state.store.values, state.slice_id) == \
            slow.query(state.q, state.store.values, state.slice_id), (seed, str(state))


def test_the_channel_dispatches_on_lists_only():
    from src.offlineProcessor.channel import relation_for
    from src.offlineProcessor.step_relation import StepRelation
    policy, dfa, _, _ = setup(0)
    assert isinstance(relation_for(policy, dfa), ListStepRelation)
    plain = typecheck(parse(open("examples/open_close.policy").read()))
    relation = relation_for(plain, compile_policy(plain).dfa)
    assert type(relation) is StepRelation


def test_compute_list_coreach_refuses_the_plain_relation():
    from src.offlineProcessor.list_coreach import compute_list_coreach
    from src.offlineProcessor.step_relation import StepRelation
    plain = typecheck(parse(open("examples/open_close.policy").read()))
    with pytest.raises(TypeError):
        compute_list_coreach(StepRelation(plain, compile_policy(plain).dfa))


# --- M14.6: artifact and objectives -------------------------------------------------------

BANK = """policy Bank {
  id : String
  register user : String
  list checked : String[2]
  event login[↓user]() well_formed true
  eventLabel Login[↓user] matches login when true
  event check[+checked]() well_formed true
  eventLabel Check[+checked] matches check when true
  event transfer[↑user](local dest : String)
    well_formed dest in checked
  eventLabel Transfer[↑user] matches transfer when true
  formula G(Transfer[↑user] implies O Login[↓user]) and F Transfer[↑user]
}"""


def bank_events(sid: str):
    from src.core.events import RawEvent
    return [RawEvent(sid, "check", {"checked": "bob"}, {}),
            RawEvent(sid, "check", {"checked": "carol"}, {}),
            RawEvent(sid, "check", {"checked": "dave"}, {}),       # full: rejected
            RawEvent(sid, "transfer", {"user": "alice"}, {"dest": "bob"}),   # unbound user
            RawEvent(sid, "login", {"user": "alice"}, {}),
            RawEvent(sid, "transfer", {"user": "alice"}, {"dest": "erin"}),  # not checked
            RawEvent(sid, "transfer", {"user": "alice"}, {"dest": "bob"}),
            RawEvent(sid, "End", {}, {})]


def decisions(monitor, sid="s"):
    return [str(monitor.check_event(e).decision) for e in bank_events(sid)]


def test_a_list_artifact_round_trips_and_monitors_the_same(tmp_path):
    import json
    import subprocess
    import sys

    from src.api import open_monitor
    from src.artifact.build import build as build_artifact
    from src.artifact.bundle import load, save
    from src.core import theory_ast as T
    from src.onlineProcessor.monitor import build

    artifact = build_artifact(BANK, explain=False)
    assert artifact.policy.lists and artifact.policy.lists[0][0] == "checked"
    where = tmp_path / "bank.json"
    save(artifact, where)
    loaded = load(where, source=BANK)
    assert loaded.policy == artifact.policy
    wf = loaded.policy.event_table["transfer"].well_formed
    assert isinstance(wf, T.InList)
    expected = decisions(build(typecheck(parse(BANK)),
                               compile_policy(typecheck(parse(BANK)))))
    assert expected == ["ACCEPT", "ACCEPT", "REJECT_BINDING", "REJECT_BINDING", "ACCEPT",
                        "REJECT_LOCAL", "ACCEPT", "ACCEPT"]
    assert decisions(open_monitor(loaded)) == expected
    probe = f"""
from src.artifact.bundle import load
from src.api import open_monitor
from tests.test_lists_offline import decisions, BANK
print(decisions(open_monitor(load({str(where)!r}, source=BANK))))
"""
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == repr(expected)
    document = json.loads(where.read_text())
    assert "lists" in document["policy"]
    assert document["key"]["compiler"].endswith("+lists-f3")    # a pre-M14 loader refuses it


@pytest.mark.parametrize("seed", range(0, 30, 4))
def test_an_objective_table_on_the_list_channel_agrees_with_the_oracle(seed):
    from src.offlineProcessor.objective import Eventually, compute_objective
    policy, dfa, _, _ = setup(seed)
    label = sorted(policy.formula_propositions)[0]
    goal = Eventually(label)
    table = compute_objective(policy, dfa, goal)
    oracle = ListExplicitOracle(policy, dfa, objective=goal)
    for state in list_configurations(oracle):
        entry = table.query(state.q, state.store.values, state.slice_id)
        assert entry == oracle.check(state).status, (seed, str(state))


# --- F3: duplicates, len / last / prev ------------------------------------------------------
#
# The same three differentials over policies whose conditions read `len`, `?L`, `last` and
# `prev` (`generate(seed, reads=True)`), at every configuration, repeated elements included.
# A read of `last`/`prev` on a short list is undefined, and the table must agree with the
# concrete step's three-valued reading of it.


def setup_reads(seed: int):
    policy = typecheck(parse(generate(seed, reads=True)))
    dfa = compile_policy(policy).dfa
    return policy, dfa, ListStepRelation(policy, dfa), ListExplicitOracle(policy, dfa)


@pytest.mark.parametrize("seed", seeds(24, every=2))
def test_reads_symbolic_and_concrete_steps_agree(seed):
    _, _, relation, oracle = setup_reads(seed)
    steps = Z3Steps(relation)
    for state in list_configurations(oracle):
        concrete = set()
        for event in oracle.events(state):
            result = concrete_step(state, event, oracle.ctx)
            if result.accepted:
                concrete.add((result.state.q, result.state.bound))
        symbolic = set()
        for after in (state.bound, *relation.upward(state.bound)):
            for target in relation.targets(state.q):
                expr = steps.instantiate(
                    steps.step(state.bound, after, state.q, target, "t"), state.store.values)
                if check(expr)[0] == "SAT":
                    symbolic.add((target, after))
        assert symbolic == concrete, (seed, str(state))


@pytest.mark.parametrize("seed", seeds(24, every=2))
def test_reads_coreach_agrees_with_both_oracles_everywhere(seed):
    from src.offlineProcessor.list_coreach import compute_list_coreach
    _, _, relation, explicit = setup_reads(seed)
    table = compute_list_coreach(relation)
    symbolic = SymbolicOracle(relation)
    assert explicit.exact
    for state in list_configurations(explicit):
        entry = table.query(state.q, state.store.values, state.slice_id)
        e = explicit.check(state)
        s = symbolic.check(state, with_witness=False)
        assert entry == e.status == s.status, (seed, str(state), entry, e.status, s.status)


def test_reads_generator_reaches_undefined_reads():
    """The differential above is only meaningful if some generated condition reads `last` or
    `prev` where the list can be too short."""
    texts = [generate(seed, reads=True) for seed in range(24)]
    assert sum("prev(" in t for t in texts) >= 8
    assert sum("last(" in t for t in texts) >= 8


# --- F3: `set` keeps the pre-F3 semantics (an append skips a value already held) ------------


def setup_sets(seed: int):
    policy = typecheck(parse(generate(seed, reads=True, sets=True)))
    dfa = compile_policy(policy).dfa
    return policy, dfa, ListStepRelation(policy, dfa), ListExplicitOracle(policy, dfa)


@pytest.mark.parametrize("seed", seeds(24, every=2))
def test_sets_symbolic_and_concrete_steps_agree(seed):
    _, _, relation, oracle = setup_sets(seed)
    steps = Z3Steps(relation)
    for state in list_configurations(oracle):
        concrete = set()
        for event in oracle.events(state):
            result = concrete_step(state, event, oracle.ctx)
            if result.accepted:
                concrete.add((result.state.q, result.state.bound))
        symbolic = set()
        for after in (state.bound, *relation.upward(state.bound)):
            for target in relation.targets(state.q):
                expr = steps.instantiate(
                    steps.step(state.bound, after, state.q, target, "t"), state.store.values)
                if check(expr)[0] == "SAT":
                    symbolic.add((target, after))
        assert symbolic == concrete, (seed, str(state))


@pytest.mark.parametrize("seed", seeds(24, every=2))
def test_sets_coreach_agrees_with_both_oracles_everywhere(seed):
    from src.offlineProcessor.list_coreach import compute_list_coreach
    _, _, relation, explicit = setup_sets(seed)
    table = compute_list_coreach(relation)
    symbolic = SymbolicOracle(relation)
    assert explicit.exact
    for state in list_configurations(explicit):
        entry = table.query(state.q, state.store.values, state.slice_id)
        e = explicit.check(state)
        s = symbolic.check(state, with_witness=False)
        assert entry == e.status == s.status, (seed, str(state), entry, e.status, s.status)


def test_a_set_has_no_last_or_prev():
    source = ("policy P { id : String\n  set s : Int[2]\n  event e[+s]() well_formed last(s) > 0"
              "\n  eventLabel E[+s] matches e when true\n  formula G E[+s]\n}")
    from src.core.diagnostics import DiagnosticError
    with pytest.raises(DiagnosticError):
        typecheck(parse(source))
