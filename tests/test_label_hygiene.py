"""M9c.0: a label left out of a letter means *false*, never *not computed*.

The policy automaton is built over the labels its formula reads (`AP_Phi`); every other
declared label stays available to objectives. The danger this guards against is silent:
drop a label from a step's meaning and it reads as false, and an oracle sharing the same
omission agrees. So the step relation raises on a label it has no meaning for, S4 refuses
to skip a label its automaton reads, and the explicit oracle always evaluates every label.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from src.automata.compile import compile_policy
from src.automata.symbolic_dfa import END, GProp
from src.core import theory_ast as T
from src.core.diagnostics import W_UNUSED_LABEL
from src.core.events import RawEvent
from src.offlineProcessor.baseline import ExplicitOracle
from src.offlineProcessor.objective import Eventually, compute_objective
from src.offlineProcessor.step_relation import StepRelation, UnknownLabelError
from src.onlineProcessor.concrete_step import StepContext, concrete_step
from src.onlineProcessor.monitor import build
from src.onlineProcessor.slice_state import RegisterStore, SliceState
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check
from tests.test_objective_differential import agree_everywhere

ROOT = Path(__file__).resolve().parents[1]

# `VeryBig` implies `Big`, and the formula reads only `Big` and `Approve`. `Order` and
# `VeryBig` are declared and unread: the policy automaton never sees them, but an objective
# may ask about `VeryBig`, and its answer depends on the stored size.
HYGIENE = """
policy Hygiene {
  id : String
  sort Size = { S, M, L }
  register size : Size

  event Order[↓size]()
    well_formed true
  eventLabel Order[↓size] matches Order when true
  eventLabel Big[↓size] matches Order when size != S
  eventLabel VeryBig[↓size] matches Order when size == L

  event Approve[↑size]()
    well_formed true
  eventLabel Approve[↑size] matches Approve when true

  formula G(Big[↓size] implies F Approve[↑size])
}
"""


@pytest.fixture(scope="module")
def hygiene():
    policy = check(parse_policy(HYGIENE))
    return policy, compile_policy(policy).dfa


# --- the alphabet -------------------------------------------------------------------------


def test_the_policy_automaton_reads_only_the_formula_labels(hygiene):
    policy, dfa = hygiene
    assert policy.formula_propositions == {"Big", "Approve"}
    assert policy.propositions == {"Order", "Big", "VeryBig", "Approve"}
    assert dfa.propositions == {"Big", "Approve", END}


def test_unread_labels_are_warned_about_not_rejected(hygiene):
    policy, _ = hygiene
    warned = {d.message.split("'")[1] for d in policy.warnings if d.code == W_UNUSED_LABEL}
    assert warned == {"Order", "VeryBig"}


def test_countdown_warns_about_start_only():
    policy = check(parse_policy((ROOT / "examples" / "countdown.policy").read_text()))
    assert [d.code for d in policy.warnings] == [W_UNUSED_LABEL]
    assert "'Start'" in policy.warnings[0].message


# --- the step relation --------------------------------------------------------------------


def approve_step(policy, dfa):
    relation = StepRelation(policy, dfa)
    full = frozenset({"size"})
    (step,) = [s for s in relation.schema_steps(full, full) if s.schema == "Approve"]
    return step


def test_another_actions_label_is_explicitly_false(hygiene):
    """`Approve` can never carry `Big`: that is a fact, stated, not a default."""
    step = approve_step(*hygiene)
    assert "Big" not in step.labels and "Big" in step.declared
    assert step.enabled(GProp("Big")) == T.FALSE


def test_a_label_with_no_meaning_raises(hygiene):
    step = approve_step(*hygiene)
    with pytest.raises(UnknownLabelError, match="Nope"):
        step.enabled(GProp("Nope"))


# --- S4 -----------------------------------------------------------------------------------


def test_s4_refuses_to_skip_a_label_the_automaton_reads(hygiene):
    policy, dfa = hygiene
    with pytest.raises(ValueError, match="Big"):
        StepContext(policy, dfa, evaluated=frozenset({"Approve"}))


def test_the_monitor_evaluates_the_formula_labels_then_each_objectives(hygiene):
    policy, dfa = hygiene
    compiled = compile_policy(policy)
    assert build(policy, compiled).ctx.evaluated == {"Big", "Approve"}
    with_goal = build(policy, compiled, objectives=(Eventually("VeryBig"),))
    assert with_goal.ctx.evaluated == {"Big", "Approve", "VeryBig"}


def test_the_oracle_evaluates_every_declared_label(hygiene):
    policy, dfa = hygiene
    oracle = ExplicitOracle(policy, dfa)
    assert oracle.ctx.evaluated is None
    start = SliceState(dfa.initial, RegisterStore(), "s")
    result = concrete_step(start, RawEvent("s", "Order", {"size": "L"}, {}), oracle.ctx)
    assert result.labels == {"Order", "Big", "VeryBig"}


# --- an objective over an unread label ----------------------------------------------------


def test_an_unread_label_is_answered_exactly_by_its_objective(hygiene):
    """Read as false, `VeryBig` would be impossible everywhere. It is possible exactly when
    the size is unbound or already `L`."""
    policy, dfa = hygiene
    table = compute_objective(policy, dfa, Eventually("VeryBig"))
    assert table.query(dfa.initial, {}, "s") == "SAT"
    assert table.query(dfa.initial, {"size": "L"}, "s") == "SAT"
    assert table.query(dfa.initial, {"size": "M"}, "s") == "UNSAT"
    assert table.query(dfa.initial, {"size": "S"}, "s") == "UNSAT"


def test_objectives_over_an_unread_label_agree_with_both_oracles_everywhere(hygiene):
    policy, _ = hygiene
    agree_everywhere(policy, "VeryBig", "Hygiene")


def test_sasquatch_findings_lists_are_read_only_by_membership():
    """`examples/mantra/sop/sasquatch.py` reports each finding once per sequence
    (`_new_findings`), so a repeated X-ray or test takes no second list slot. Dropping a
    repeat is invisible to the policy only while it asks nothing of `broken` and `deficient`
    but `x in L` (a repeat never changes membership): no `len`, `last`, `prev` or `?L`."""
    import re
    path = Path(__file__).resolve().parents[1] / "policies" / "mantra" / "sneaky_sasquatch" \
        / "sasquatch_findings.policy"
    code = "\n".join(line.split("//")[0] for line in path.read_text().splitlines())
    for name in ("broken", "deficient"):
        assert re.search(rf"\blist\s+{name}\b", code), name
        assert not re.search(rf"(len|last|prev)\s*\(\s*{name}\s*\)|\?{name}\b", code), name
