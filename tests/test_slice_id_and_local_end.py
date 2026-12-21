"""The two design changes of 2026-09-24: `id` in conditions, and a per-sequence End.

`id` is the sequence's own id. Conditions read it like a register, but it is bound from the
first event, so it has no port, no bit in the register mask, and no "unbound" state: the
CoReach table keeps exactly |Q| * 2^r entries, each with one extra parameter.

A local End terminates one sequence. It is accepted only where that sequence may legally
end — `Terminal(q)`, never `CoReach`. The id may be reused afterwards: its next event
starts a new sequence from the initial state with no registers bound.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from src.automata.compile import compile_policy
from src.offlineProcessor.baseline import SymbolicOracle
from src.offlineProcessor.step_relation import StepRelation
from src.onlineProcessor.monitor import build
from src.onlineProcessor.result import Decision
from src.onlineProcessor.slice_state import RegisterStore, SliceState
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

ROOT = Path(__file__).resolve().parents[1]
OWNER = (ROOT / "examples" / "owner_release.policy").read_text()
OPEN_CLOSE = (ROOT / "examples" / "open_close.policy").read_text()


def event(slice_id: str, action: str, **payload) -> str:
    body = {"id": slice_id, "action": action}
    if payload:
        body["payload"] = payload
    return json.dumps(body)


@pytest.fixture
def owner():
    policy = check(parse_policy(OWNER))
    return build(policy, compile_policy(policy))


@pytest.fixture
def files():
    policy = check(parse_policy(OPEN_CLOSE))
    return build(policy, compile_policy(policy))


# --- id -----------------------------------------------------------------------------------


def test_a_sequence_may_claim_what_it_can_release(owner):
    assert owner.check_candidate(event("alice", "claim", owner="alice")).accepted
    assert owner.check_candidate(event("alice", "release", owner="alice")).accepted
    assert owner.check_end().accepted


def test_claiming_for_someone_else_is_not_extendable(owner):
    """Only `bob` could ever release it, and `alice` is not `bob`: the obligation can never
    be discharged. The graph has the path; `owner == id` rules it out."""
    before = owner.table
    result = owner.check_candidate(event("alice", "claim", owner="bob"))
    assert result.decision is Decision.REJECT_TEMPORAL
    assert result.stage == "S5"
    assert owner.table is before


def test_the_same_claim_is_fine_in_the_owners_own_sequence(owner):
    """Identical event, different id, different answer: extendability depends on `id`."""
    assert owner.check_candidate(event("bob", "claim", owner="bob")).accepted


def test_a_release_by_the_wrong_sequence_fails_well_formedness(owner):
    """The monitor never lets such a state arise (the claim is rejected at S5), so step it
    directly: a stored owner that is not the sequence id fails `owner == id` at S3b."""
    from src.ingest import decode_event
    from src.onlineProcessor.concrete_step import concrete_step
    claimed = owner.ctx.dfa.step(owner.ctx.dfa.initial, {"claim"})
    state = SliceState(claimed, RegisterStore({"owner": "bob"}), "alice")
    release = decode_event(event("alice", "release", owner="bob"), owner.ctx.policy)
    result = concrete_step(state, release, owner.ctx)
    assert result.decision is Decision.REJECT_LOCAL
    assert "`owner == id`" in result.render()


def test_id_is_not_a_register(owner):
    """No port, no mask bit: the table size is unchanged, and every entry takes the id."""
    table = owner.extendability.table
    assert table.registers == ("owner",)
    assert len(table.entries) == len(owner.ctx.dfa.states) * 2
    claimed = owner.ctx.dfa.step(owner.ctx.dfa.initial, {"claim"})
    assert "s@id" in str(table.template(claimed, {"owner"}))


def test_the_bounded_oracle_agrees_on_id(owner):
    oracle = SymbolicOracle(StepRelation(owner.ctx.policy, owner.ctx.dfa))
    claimed = owner.ctx.dfa.step(owner.ctx.dfa.initial, {"claim"})
    for sid, holder, expected in (("alice", "alice", "SAT"), ("alice", "bob", "UNSAT"),
                                  ("bob", "bob", "SAT"), ("", "", "SAT")):
        state = SliceState(claimed, RegisterStore({"owner": holder}), sid)
        assert oracle.check(state).status == expected, (sid, holder)
        assert owner.extendability.table.query(claimed, {"owner": holder}, sid) == expected


def test_the_artifact_carries_the_id_parameter(tmp_path, owner):
    from src.offlineProcessor.cache import ArtifactKey, save
    key = ArtifactKey.of(OWNER)
    save(owner.extendability.table, key, tmp_path / "t.json")
    claimed = owner.ctx.dfa.step(owner.ctx.dfa.initial, {"claim"})
    probe = f"""
from src.offlineProcessor.cache import ArtifactKey, load
t = load({str(tmp_path / 't.json')!r}, ArtifactKey({key.policy_hash!r}))
mine = t.query({claimed}, {{"owner": "alice"}}, "alice")
theirs = t.query({claimed}, {{"owner": "bob"}}, "alice")
print(mine, theirs)
"""
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         cwd=ROOT, check=True).stdout.strip()
    assert out == "SAT UNSAT"


# --- local End ----------------------------------------------------------------------------


def test_a_sequence_cannot_end_with_an_obligation_open(files):
    assert files.check_candidate(event("1", "open", file="docs/a.py")).accepted
    before = files.table
    result = files.check_candidate(event("1", "End"))
    assert result.decision is Decision.REJECT_END
    assert "file='docs/a.py'" in result.render()
    assert files.table is before


def test_a_sequence_ends_once_it_owes_nothing(files):
    assert files.check_candidate(event("1", "open", file="docs/a.py")).accepted
    assert files.check_candidate(event("1", "close", file="docs/a.py")).accepted
    assert files.check_candidate(event("1", "End")).accepted
    assert files.table.active == ()


def test_an_ended_id_starts_again_from_the_initial_state(files):
    """After a local End the id's next event begins a new sequence: the old register
    values are gone, so rebinding `file` to a different value is no write-once conflict."""
    assert files.check_candidate(event("1", "open", file="docs/a.py")).accepted
    assert files.check_candidate(event("1", "close", file="docs/a.py")).accepted
    assert files.check_candidate(event("1", "End")).accepted
    assert files.state_of("1") == SliceState(files.ctx.dfa.initial, slice_id="1")
    assert files.check_candidate(event("1", "open", file="docs/b.py")).accepted
    assert files.state_of("1").store["file"] == "docs/b.py"


def test_a_reused_id_owes_what_its_new_sequence_opened(files):
    assert files.check_candidate(event("1", "End")).accepted     # untouched: may end
    assert files.check_candidate(event("1", "End")).accepted     # and again, still empty
    assert files.check_candidate(event("1", "open", file="docs/b.py")).accepted
    result = files.check_candidate(event("1", "End"))
    assert result.decision is Decision.REJECT_END
    assert "file='docs/b.py'" in result.render()
    assert not files.check_end().accepted
    assert files.check_candidate(event("1", "close", file="docs/b.py")).accepted
    assert files.check_end().accepted


def test_a_reused_id_is_not_bound_by_its_earlier_sequence(files):
    """The earlier sequence's `file` must not leak: `close` reads the new binding."""
    assert files.check_candidate(event("1", "open", file="docs/a.py")).accepted
    assert files.check_candidate(event("1", "close", file="docs/a.py")).accepted
    assert files.check_candidate(event("1", "End")).accepted
    assert files.check_candidate(event("1", "open", file="docs/b.py")).accepted
    assert files.check_candidate(event("1", "close", file="docs/a.py")).decision \
        is Decision.REJECT_BINDING


def test_ending_one_sequence_leaves_the_others_alone(files):
    assert files.check_candidate(event("1", "open", file="a")).accepted
    assert files.check_candidate(event("2", "open", file="b")).accepted
    assert files.check_candidate(event("2", "close", file="b")).accepted
    assert files.check_candidate(event("2", "End")).accepted
    assert files.state_of("1").store["file"] == "a"
    assert files.check_candidate(event("1", "close", file="a")).accepted


def test_global_end_asks_only_the_sequences_still_open(files):
    assert files.check_candidate(event("1", "open", file="a")).accepted
    assert files.check_candidate(event("1", "close", file="a")).accepted
    assert files.check_candidate(event("1", "End")).accepted
    assert files.check_candidate(event("2", "open", file="b")).accepted
    result = files.check_end()
    assert result.decision is Decision.REJECT_END
    assert "'2'" in result.render() and "'1'" not in result.render()


def test_an_end_carrying_a_payload_is_rejected_at_S2(files):
    result = files.check_candidate(json.dumps(
        {"id": "1", "action": "End", "payload": {"file": "x"}}))
    assert result.decision is Decision.REJECT_SHAPE


def test_the_task_block_tells_the_generator_about_id_and_End(files):
    from src.ingest.schema import json_schema, task_block
    text = task_block(files.ctx.policy)
    assert '"action": "End"' in text
    assert "`id`" in text
    actions = [b["properties"]["action"]["const"] for b in json_schema(files.ctx.policy)["oneOf"]]
    assert actions[-1] == "End"
