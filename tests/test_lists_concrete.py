"""M14.2 — the concrete semantics of list persistent variables.

`+L` offering v: v fills the next slot, even if it is already in L (F3: duplicates are
appended); if L is full, the event is `REJECT_BINDING` / `E_LIST_FULL` and nothing changes.
Conditions read the list after the event's own update. A local End forgets the lists with
the rest of the slice. A `set` (F3) skips a value it already holds.
"""

from __future__ import annotations

import pytest
from src.automata.compile import compile_policy
from src.core.diagnostics import DiagnosticError
from src.core.events import RawEvent
from src.ingest import decode_event
from src.onlineProcessor.concrete_step import E_LIST_FULL, StepContext, concrete_step
from src.onlineProcessor.monitor import build
from src.onlineProcessor.result import Decision
from src.onlineProcessor.slice_state import ListFull, RegisterStore, SliceState
from src.parser.parse import parse
from src.parser.typecheck import check

POLICY = """policy Lists {
  id : String
  list seen : Int[2]
  event put[+seen](local probe : Int) well_formed true
  eventLabel Put[+seen] matches put when true
  eventLabel PutProbeSeen[+seen] matches put when probe in seen
  event ask[](local x : Int) well_formed x in seen
  eventLabel Ask[] matches ask when true
  formula G(Ask[] implies O Put[+seen])
}"""


@pytest.fixture(scope="module")
def ctx():
    policy = check(parse(POLICY))
    return StepContext(policy, compile_policy(policy).dfa)


def put(v: int, probe: int = 0) -> RawEvent:
    return RawEvent("s", "put", {"seen": v}, {"probe": probe})


def run(ctx, events, state=None):
    state = state or SliceState(ctx.dfa.initial, slice_id="s")
    results = []
    for event in events:
        result = concrete_step(state, event, ctx)
        results.append(result)
        if result.accepted:
            state = result.state
    return state, results


# --- the store -------------------------------------------------------------------------


def test_the_store_fills_slots_in_order_and_keeps_repeats():
    store = RegisterStore()
    store = store.extend("l", 5, 2)
    assert store.list_values("l") == (5,)
    store = store.extend("l", 5, 2)                               # a repeat takes a slot
    assert store.list_values("l") == (5, 5)
    assert store.values == {"l#0": 5, "l#1": 5}                   # two write-once slots
    with pytest.raises(ListFull):
        store.extend("l", 9, 2)
    with pytest.raises(ListFull):
        store.extend("l", 5, 2)                                   # present, but full


# --- each row of the table ------------------------------------------------------------


def test_a_new_value_fills_the_next_slot(ctx):
    state, results = run(ctx, [put(1), put(2)])
    assert all(r.accepted for r in results)
    assert state.store.list_values("seen") == (1, 2)


def test_a_present_value_takes_a_slot(ctx):
    state, results = run(ctx, [put(1), put(1), put(1)])
    assert [r.accepted for r in results] == [True, True, False]
    assert results[-1].diagnostics[0].code == E_LIST_FULL
    assert state.store.list_values("seen") == (1, 1)


def test_a_new_value_on_a_full_list_is_rejected(ctx):
    state, results = run(ctx, [put(1), put(2), put(3)])
    rejection = results[-1]
    assert rejection.decision is Decision.REJECT_BINDING
    assert rejection.diagnostics[0].code == E_LIST_FULL
    assert "seen already holds 2 values (1, 2)" in rejection.render()
    assert state.store.list_values("seen") == (1, 2)             # unchanged


def test_a_present_value_on_a_full_list_is_rejected(ctx):
    state, results = run(ctx, [put(1), put(2), put(2)])
    assert results[-1].diagnostics[0].code == E_LIST_FULL
    assert state.store.list_values("seen") == (1, 2)


# --- reads -----------------------------------------------------------------------------


def test_conditions_read_the_list_after_the_update(ctx):
    _, results = run(ctx, [put(4, probe=4)])
    assert "PutProbeSeen" in results[0].labels                 # 4 is in the list it just joined
    _, results = run(ctx, [put(4, probe=5)])
    assert "PutProbeSeen" not in results[0].labels


def test_membership_in_well_formed(ctx):
    state, _ = run(ctx, [put(1)])
    assert concrete_step(state, RawEvent("s", "ask", {}, {"x": 1}), ctx).accepted
    missing = concrete_step(state, RawEvent("s", "ask", {}, {"x": 2}), ctx)
    assert missing.decision is Decision.REJECT_LOCAL
    empty = concrete_step(SliceState(ctx.dfa.initial, slice_id="s"),
                          RawEvent("s", "ask", {}, {"x": 1}), ctx)
    assert empty.decision is Decision.REJECT_LOCAL                  # an empty list holds nothing


# --- the monitor and the wire ----------------------------------------------------------


@pytest.fixture
def monitor():
    policy = check(parse(POLICY))
    return build(policy, compile_policy(policy), exact=False)


def test_a_full_list_rejection_never_mutates_the_monitor(monitor):
    for v in (1, 2):
        assert monitor.check_event(put(v)).accepted
    before, history = monitor.table, list(monitor.history)
    assert monitor.check_event(put(3)).decision is Decision.REJECT_BINDING
    assert monitor.table is before and monitor.history == history


def test_a_local_end_forgets_the_lists(monitor):
    for v in (1, 2):
        assert monitor.check_event(put(v)).accepted
    assert monitor.check_event(RawEvent("s", "End", {}, {})).accepted
    assert monitor.check_event(put(3)).accepted                      # a new sequence
    assert monitor.state_of("s").store.list_values("seen") == (3,)


def test_the_extend_field_decodes_from_json(monitor):
    event = decode_event('{"id": "s", "action": "put", "payload": {"seen": 7},'
                         ' "locals": {"probe": 0}}', monitor.ctx.policy)
    assert event.payload == {"seen": 7}
    with pytest.raises(DiagnosticError):
        decode_event('{"id": "s", "action": "put", "payload": {"seen": "x"},'
                     ' "locals": {"probe": 0}}', monitor.ctx.policy)


def test_the_task_block_tells_the_model_about_the_list():
    from src.ingest import task_block
    text = task_block(check(parse(POLICY)))
    assert "adds `payload.seen` to the list `seen`" in text
    assert "at most 2 values, each event adding one (a repeated value too)" in text


def test_a_json_list_event_replays_end_to_end():
    from src.api import open_monitor
    from src.artifact.build import build as build_artifact
    monitor = open_monitor(build_artifact(POLICY, explain=False))
    replies = ['{"id": "s", "action": "put", "payload": {"seen": "R"}, "locals": {"probe": "R"}}']
    assert all(not monitor.check_candidate(r).accepted for r in replies)   # Int list, "R"
    ok = ['{"id": "s", "action": "put", "payload": {"seen": 1}, "locals": {"probe": 0}}',
          '{"id": "s", "action": "ask", "locals": {"x": 1}}',
          '{"id": "s", "action": "End"}']
    assert [monitor.check_candidate(r).accepted for r in ok] == [True, True, True]


# --- F3: a `set` skips a value it already holds ---------------------------------------------

SET_POLICY = POLICY.replace("list seen : Int[2]", "set seen : Int[2]")


@pytest.fixture(scope="module")
def set_ctx():
    policy = check(parse(SET_POLICY))
    assert policy.is_set("seen") and not check(parse(POLICY)).is_set("seen")
    return StepContext(policy, compile_policy(policy).dfa)


def test_a_set_skips_a_present_value(set_ctx):
    state, results = run(set_ctx, [put(1), put(1), put(2), put(2)])
    assert all(r.accepted for r in results)
    assert state.store.list_values("seen") == (1, 2)


def test_a_new_value_on_a_full_set_is_rejected(set_ctx):
    state, results = run(set_ctx, [put(1), put(2), put(3)])
    assert results[-1].diagnostics[0].code == E_LIST_FULL
    assert "distinct seen values" in results[-1].render()


def test_the_task_block_tells_the_model_about_the_set():
    from src.ingest import task_block
    text = task_block(check(parse(SET_POLICY)))
    assert "to the set `seen`" in text and "at most 2 distinct values" in text


def test_a_set_policy_prints_and_round_trips_its_kind(tmp_path):
    from src.artifact.build import build as build_artifact
    from src.artifact.bundle import load, save
    from src.parser import pretty
    once = pretty.policy(parse(SET_POLICY))
    assert "set seen : Int[2]" in once and pretty.policy(parse(once)) == once
    artifact = build_artifact(SET_POLICY, explain=False)
    save(artifact, tmp_path / "set.json")
    loaded = load(tmp_path / "set.json", source=SET_POLICY)
    assert loaded.policy.is_set("seen")
