"""O0 (plan §6.5): the query memo changes how often the solver runs, never what it answers."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from tests.policy_generator import SLICE_IDS, generate
from tests.test_extendability_regressions import SMALL_CONFIRM

from src.automata.compile import compile_policy
from src.offlineProcessor.baseline import ExplicitOracle
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.step_relation import StepRelation
from src.offlineProcessor.table import QueryMemo
from src.onlineProcessor.monitor import build
from src.onlineProcessor.result import Decision
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

ROOT = Path(__file__).resolve().parents[3]
_USE: Counter = Counter()


def load(name: str):
    policy = check(parse_policy((ROOT / "examples" / name).read_text()))
    return policy, compile_policy(policy).dfa


def table_of(policy, dfa):
    return compute_coreach(StepRelation(policy, dfa))


# --- the key --------------------------------------------------------------------------


def test_the_key_keeps_the_id_when_the_entry_reads_it():
    """OwnerRelease: after claim(owner="bob") the same (q, nu) is completable in slice bob
    and not in slice alice. A key without the id would hand alice bob's answer."""
    policy, dfa = load("owner_release.policy")
    table = table_of(policy, dfa)
    memo = QueryMemo(table)
    q = dfa.step(dfa.initial, {"claim"})
    store = {"owner": "bob"}
    assert memo.query(q, store, "bob") == "SAT"
    assert memo.query(q, store, "alice") == "UNSAT"
    assert memo.stats.hits == 0 and memo.stats.misses == 2


def test_the_key_drops_the_id_when_the_entry_never_reads_it():
    """OpenClose never mentions `id`, so two slices asking the same thing share one answer."""
    policy, dfa = load("open_close.policy")
    memo = QueryMemo(table_of(policy, dfa))
    q = dfa.step(dfa.initial, {"open"})
    assert memo.query(q, {"file": "usr/x"}, "1") == "UNSAT"
    assert memo.query(q, {"file": "usr/x"}, "2") == "UNSAT"
    assert memo.stats.hits == 1


def test_the_key_drops_registers_the_entry_no_longer_reads():
    """At the initial state every obligation is discharged; the stored file is irrelevant,
    so different files share one answer — but only within the same mask."""
    policy, dfa = load("open_close.policy")
    memo = QueryMemo(table_of(policy, dfa))
    registers, _ = memo.table.mentions(dfa.initial, frozenset({"file"}))
    assert registers == frozenset()
    assert memo.query(dfa.initial, {"file": "a"}, "1") == "SAT"
    assert memo.query(dfa.initial, {"file": "b"}, "1") == "SAT"
    assert memo.query(dfa.initial, {}, "1") == "SAT"          # different mask: a miss
    assert (memo.stats.hits, memo.stats.misses) == (1, 2)


# --- what is and is not stored ----------------------------------------------------------


def test_unknown_is_never_stored():
    policy = check(parse_policy(SMALL_CONFIRM))
    dfa = compile_policy(policy).dfa
    table = table_of(policy, dfa)
    real = table.decide
    answers = iter([("UNKNOWN", True)])
    table.decide = lambda *a, **k: next(answers, None) or real(*a, **k)
    memo = QueryMemo(table)
    q = dfa.step(dfa.initial, {"Transfer", "Big"})
    assert memo.query(q, {"amount": 5}, "t") == "UNKNOWN"
    assert len(memo) == 0 and memo.stats.unknown == 1
    assert memo.query(q, {"amount": 5}, "t") == "SAT"          # asked again, not remembered
    assert memo.stats.hits == 0 and len(memo) == 1


def test_a_full_memo_evicts_and_stays_correct():
    policy = check(parse_policy(SMALL_CONFIRM))
    dfa = compile_policy(policy).dfa
    table = table_of(policy, dfa)
    memo = QueryMemo(table, capacity=1)
    q = dfa.step(dfa.initial, {"Transfer", "Big"})
    for amount in (5, 5000, 5, 5000):
        assert memo.query(q, {"amount": amount}, "t") == table.query(q, {"amount": amount})
    assert len(memo) == 1 and memo.stats.evictions == 3 and memo.stats.hits == 0


def test_a_memo_needs_room():
    policy = check(parse_policy(SMALL_CONFIRM))
    with pytest.raises(ValueError):
        QueryMemo(table_of(policy, compile_policy(policy).dfa), capacity=0)


# --- in the monitor ---------------------------------------------------------------------


def test_a_retried_rejection_costs_no_solver_call():
    """The model repeats an action rejected at S5: the second answer comes from memory."""
    policy = check(parse_policy(SMALL_CONFIRM))
    monitor = build(policy, compile_policy(policy))
    bad = ('{"id": "t", "action": "Transfer", "payload": {"amount": 5000},'
           ' "locals": {"limit": 1}}')
    first = monitor.check_candidate(bad)
    stats = monitor.memo_stats()["Trivial"]
    calls = stats.solver_calls
    second = monitor.check_candidate(bad)
    assert first.decision == second.decision == Decision.REJECT_TEMPORAL
    assert stats.solver_calls == calls and stats.hits == 1


def test_memo_off_means_no_memo():
    policy = check(parse_policy(SMALL_CONFIRM))
    monitor = build(policy, compile_policy(policy), memo=False)
    assert monitor.memo_stats() == {}


@pytest.mark.parametrize("seed", range(0, 30, 3))
def test_memo_on_and_off_decide_identically(seed):
    """Random walks over generated policies, several slices interleaved, bad candidates
    included: every decision must match, and the memo must actually be used."""
    policy = check(parse_policy(generate(seed)))
    compiled = compile_policy(policy)
    with_memo = build(policy, compiled)
    without = build(policy, compiled, memo=False)
    oracle = ExplicitOracle(policy, compiled.dfa)
    rng = random.Random(seed)
    for _ in range(60):
        slice_id = rng.choice(SLICE_IDS)
        candidates = list(oracle.events(with_memo.state_of(slice_id)))
        if not candidates:
            continue
        chosen = replace(rng.choice(candidates), slice_id=slice_id)
        a = with_memo.check_event(chosen)
        b = without.check_event(chosen)
        assert a.decision == b.decision, (seed, chosen)
        assert with_memo.table == without.table
    stats = with_memo.memo_stats()["Trivial"]
    _USE["hits"] += stats.hits
    _USE["misses"] += stats.misses
    _USE["accepted"] += len(with_memo.history)


def test_the_walks_really_exercised_the_memo():
    if not _USE:
        pytest.skip("run together with test_memo_on_and_off_decide_identically")
    # A miss happens once per distinct (state, stored values) key, so the miss count is
    # bounded by the reachable keys: 20 with the M13 automaton, whatever the walk length.
    assert _USE["hits"] > 20 and _USE["misses"] >= 10 and _USE["accepted"] > 100, _USE
