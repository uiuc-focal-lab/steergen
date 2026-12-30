"""What the monitor answers, and the shape of a rejection.

The spec (§7.3) has two rejecting outcomes. This package refines the first into four,
because a generator emits a *string*: malformed JSON, a field of the wrong sort, a
write-once conflict and a false `well_formed` are four different mistakes with four
different repairs, and collapsing them destroys exactly what the system exists to report.

The refinement is checked rather than assumed: `spec_decision` folds them back, and a
conformance test asserts that the folded monitor is the spec's algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from ..core.diagnostics import Diagnostic


class Decision(StrEnum):
    ACCEPT = "ACCEPT"
    REJECT_SYNTAX = "REJECT_SYNTAX"        # S1: not parsable as JSON
    REJECT_SHAPE = "REJECT_SHAPE"          # S2: wrong fields or wrong sorts
    REJECT_BINDING = "REJECT_BINDING"      # S3a: write-once conflict or unbound use
    REJECT_LOCAL = "REJECT_LOCAL"          # S3b: well-formedness is false
    REJECT_TEMPORAL = "REJECT_TEMPORAL"    # S4/S5: no compliant completion exists
    REJECT_END = "REJECT_END"              # a slice cannot terminate here
    UNKNOWN_SOLVER = "UNKNOWN_SOLVER"      # fail-closed; never a policy violation


#: The four that are the spec's single `REJECT_LOCAL`.
LOCAL_DECISIONS = frozenset({
    Decision.REJECT_SYNTAX, Decision.REJECT_SHAPE,
    Decision.REJECT_BINDING, Decision.REJECT_LOCAL,
})

STAGES = {
    Decision.REJECT_SYNTAX: "S1", Decision.REJECT_SHAPE: "S2",
    Decision.REJECT_BINDING: "S3a", Decision.REJECT_LOCAL: "S3b",
    Decision.REJECT_TEMPORAL: "S4", Decision.REJECT_END: "End",
    Decision.UNKNOWN_SOLVER: "S5",
}


def spec_decision(decision: Decision) -> str:
    """Fold back to the spec's outcomes, so the refinement cannot drift into a change."""
    if decision in LOCAL_DECISIONS:
        return "REJECT_LOCAL"
    return str(decision)


@dataclass(frozen=True)
class Rejection:
    """A stopped stage: what went wrong, where, and what would have been right."""

    decision: Decision
    diagnostics: tuple[Diagnostic, ...]
    #: Concrete repairs, in the generator's terms. Not "invalid" but "give a Real", "amount
    #: is already 5000 for this slice", "a Confirmed must still occur".
    repairs: tuple[str, ...] = ()
    stage: str = ""
    #: M9c: `explain.Feedback` for a temporal rejection, when the monitor explains.
    feedback: object | None = None

    def __post_init__(self) -> None:
        if not self.stage:
            object.__setattr__(self, "stage", STAGES.get(self.decision, ""))

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(d.code for d in self.diagnostics)

    @property
    def accepted(self) -> bool:
        return False

    def render(self) -> str:
        """Prose for the generator, one `## ` section per question it may have."""
        parts = [f"{self.decision} at {self.stage}", "",
                 "## Problem", *(d.render() for d in self.diagnostics), ""]
        repairs = self.repairs
        if self.feedback is not None:
            from ..explain.render_llm import fixes, to_prose
            parts += [to_prose(self.feedback), ""]
            found = fixes(self.feedback)
            if getattr(self.feedback, "keeps_repairs", False):   # adds to the stage's repair
                repairs = tuple(dict.fromkeys((*repairs, *found)))
            else:
                repairs = found or repairs      # what the feedback found, if definite
        if repairs:
            parts += ["## How to fix", *(f"- {r[:1].upper()}{r[1:]}" for r in repairs), ""]
        return "\n".join(parts).rstrip()

    def __str__(self) -> str:
        return self.render()


@dataclass(frozen=True)
class Accepted:
    """A committed successor, plus what the automaton saw."""

    state: object                      # SliceState; untyped here to keep the import acyclic
    labels: frozenset[str] = field(default_factory=frozenset)
    decision: Decision = Decision.ACCEPT

    @property
    def accepted(self) -> bool:
        return True


StepResult = Accepted | Rejection
