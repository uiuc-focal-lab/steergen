"""F10: the shortest sequences that end in exactly the refused event.

Checked against brute force over generated policies with finite sorts: for every reachable
configuration and every event the explicit oracle can offer that is refused there (or
accepted into a configuration with no completion), the shortest sequence of at most `k_max`
concrete events, none of them a call of the same action before the last, that ends in
exactly that event and leaves a completion. `exact_paths` must find that depth (or none),
every path it returns must replay and end in the event itself, and the search it steers with
the exact condition (`ExactOnward`) must never reach a dead end.
"""

from __future__ import annotations

import pytest
from tests.explain_policies import COUNTDOWN
from tests.list_policy_generator import generate as generate_list
from tests.policy_generator import SLICE_IDS, generate

from src.core.events import RawEvent
from src.explain.cascade import exact_paths
from src.explain.exact import ExactOnward
from src.explain.search import Budget
from src.explain.tests.support import after, oracle_for, setup
from src.onlineProcessor.concrete_step import concrete_step

K_MAX = 3


def gated(seed: int) -> str:
    """A policy where the refused event's own values decide what must come first: the
    target `T` carries a colour `c` (and maybe reads a register `a` that `P0` binds), its
    letters depend on `c`, and each letter needs its own earlier events (`O`), so `WithinK`
    for `T` can hold well before a given `T(c)` is reachable."""
    import random
    rng = random.Random(seed)
    reads = rng.random() < 0.5
    lines = [f"policy Gated{seed} {{ id : String", "  sort Color = { R, G, B }"]
    if reads:
        lines.append("  register a : Color")
    preds = []
    for i in range(3):
        port = "↓a" if reads and i == 0 else ""
        local = "local d : Color" if rng.random() < 0.5 else ""
        guard = "d != B" if local and rng.random() < 0.5 else "true"
        lines.append(f"  event P{i}[{port}]({local}) well_formed {guard}")
        lines.append(f"  eventLabel Q{i}[{port}] matches P{i} when true")
        preds.append(f"Q{i}[{port}]")
    tport = "↑a" if reads else ""
    tguard = rng.choice(["true", "c != G"] + (["c == a", "c != a"] if reads else []))
    lines.append(f"  event T[{tport}](local c : Color) well_formed {tguard}")
    lines.append(f"  eventLabel Any[{tport}] matches T when true")
    clauses = []
    for colour in ("R", "G", "B"):
        lines.append(f"  eventLabel T{colour}[{tport}] matches T when c == {colour}")
        needs = rng.sample(preds, k=rng.choice((0, 1, 1, 2, 2)))
        for need in needs:
            clauses.append(f"G(T{colour}[{tport}] implies O {need})")
    clauses.append(rng.choice([f"G(Any[{tport}] implies O {preds[2]})", "true",
                               f"F Any[{tport}]"]))
    lines.append("  formula " + " and ".join(clauses))
    lines.append("}")
    return "\n".join(lines)


def extendable(explainer, state) -> bool:
    return explainer.table.query(state.q, state.store.values, state.slice_id) == "SAT"


def lands(explainer, oracle, state, event) -> bool:
    result = concrete_step(state, event, oracle.ctx)
    return result.accepted and extendable(explainer, result.state)


def brute_exact_depth(explainer, oracle, state, target: RawEvent, k_max: int) -> int | None:
    """The fewest events (2..k_max) ending in exactly `target`, with no call of its action
    before it, after which a completion exists; None if there is none."""
    frontier = [state]
    for depth in range(2, k_max + 1):
        following = []
        for current in frontier:
            for event in oracle.events(current):
                if event.action == target.action:
                    continue
                result = concrete_step(current, event, oracle.ctx)
                if result.accepted:
                    following.append(result.state)
        frontier = list({(s.q, tuple(sorted(s.store.values.items()))): s
                         for s in following}.values())
        if any(lands(explainer, oracle, s, target) for s in frontier):
            return depth
    return None


def refused_targets(explainer, oracle, state):
    """Events the oracle offers that do not land in an extendable configuration now."""
    for event in oracle.events(state):
        if not lands(explainer, oracle, state, event):
            yield event


def check_policy(source: str, depth: int = 1, limit: int = 40) -> int:
    policy, compiled, explainer = setup(source, K_MAX)
    oracle = oracle_for(explainer.policy, compiled.dfa)
    checked = 0
    for state in oracle.reachable(depth, SLICE_IDS[0]):
        for target in list(refused_targets(explainer, oracle, state))[:limit]:
            budget = Budget()
            paths, found = exact_paths(explainer, state, target, budget)
            expected = brute_exact_depth(explainer, oracle, state, target, K_MAX)
            assert found == expected, (str(state), target, found, expected)
            assert budget.dead_ends == 0, (str(state), target)
            assert bool(paths) == (expected is not None)
            for path in paths:
                assert len(path.steps) == found
                last = path.steps[-1].event
                assert (last.action, dict(last.payload), dict(last.locals)) == \
                    (target.action, dict(target.payload), dict(target.locals))
                assert target.action not in path.actions[:-1]
                current = state
                for step in path.steps:
                    result = concrete_step(current, step.event, explainer.stepper.full)
                    assert result.accepted and (current.q, result.state.q) == step.edge
                    current = result.state
                assert extendable(explainer, current)
            checked += 1
    return checked


@pytest.mark.parametrize("seed", [pytest.param(s, marks=() if s % 4 == 0 else pytest.mark.slow)
                                  for s in range(16)])
def test_exact_depth_matches_brute_force(seed):
    check_policy(generate(seed))


@pytest.mark.parametrize("seed", [pytest.param(s, marks=() if s % 4 == 0 else pytest.mark.slow)
                                  for s in range(16)])
def test_exact_depth_matches_brute_force_on_lists(seed):
    check_policy(generate_list(seed, reads=True))


@pytest.mark.parametrize("seed", [pytest.param(s, marks=() if s % 3 == 0 else pytest.mark.slow)
                                  for s in range(24)])
def test_exact_depth_matches_brute_force_on_gated_policies(seed):
    check_policy(gated(seed), depth=2)


def test_the_differential_sees_exact_paths():
    """The comparison is only worth something if many refused events have an exact path,
    some of them longer than the shortest sequence to any call of the action."""
    found = 0
    for seed in range(0, 24, 3):
        policy, compiled, explainer = setup(gated(seed), K_MAX)
        oracle = oracle_for(explainer.policy, compiled.dfa)
        for state in oracle.reachable(1, SLICE_IDS[0]):
            for target in list(refused_targets(explainer, oracle, state))[:40]:
                if brute_exact_depth(explainer, oracle, state, target, K_MAX):
                    found += 1
    assert found >= 10


# --- a named case where `WithinK` holds earlier than the exact depth -----------------------

GATED = """policy Gated {
  id : String
  event approve[]() well_formed true
  eventLabel Approved[] matches approve when true
  event audit[]() well_formed true
  eventLabel Audited[] matches audit when true
  event pay[](local amount : Int) well_formed amount > 0
  eventLabel Pay[] matches pay when true
  eventLabel BigPay[] matches pay when amount > 100
  formula G(BigPay[] implies (O Approved[] and O Audited[])) and G(Pay[] implies O Approved[])
}"""


def test_within_k_holds_before_the_exact_depth():
    """From the start, a small payment needs one step first (`approve`), so `WithinK(pay, 2)`
    holds. The refused `pay(500)` also needs `audit`: its exact depth is 3, and the exact
    condition rules depth 2 out without a dead end."""
    policy, compiled, explainer = setup(GATED, K_MAX)
    state = after(policy, compiled.dfa, [])
    target = RawEvent("s", "pay", {}, {"amount": 500})
    assert explainer.ask(explainer.objective_table("pay", 2), state, Budget()) == "SAT"
    exact = ExactOnward(explainer.stepper, explainer.table, state, target, 2)
    assert explainer.stepper.solve([exact.node(0, state.q, state.bound)], state,
                                   Budget())[0] == "UNSAT"
    budget = Budget()
    paths, depth = exact_paths(explainer, state, target, budget)
    assert depth == 3 and budget.dead_ends == 0
    assert {p.actions for p in paths} == {("approve", "audit", "pay"), ("audit", "approve", "pay")}
    assert all(p.steps[-1].event.locals == {"amount": 500} for p in paths)


def test_an_exact_path_keeps_a_register_the_target_reads():
    """COUNTDOWN binds the colour at `Start`; a refused `Fire` carrying a colour must be
    reached through a `Start` that binds that same colour."""
    policy, compiled, explainer = setup(COUNTDOWN, 5)
    state = after(policy, compiled.dfa, [])
    fires = [e for e in oracle_for(policy, compiled.dfa).events(state) if e.action == "Fire"]
    for target in fires:
        paths, _ = exact_paths(explainer, state, target, Budget())
        for path in paths:
            for step in path.steps:
                for register, value in target.payload.items():
                    if register in step.event.payload:
                        assert step.event.payload[register] == value
