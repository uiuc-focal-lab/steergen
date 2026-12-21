"""Named policies and helpers shared by the M9c tests."""

from __future__ import annotations

from pathlib import Path

from src.automata.compile import compile_policy
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check
from tests.test_extendability_regressions import SMALL_CONFIRM
from tests.test_label_hygiene import HYGIENE

ROOT = Path(__file__).resolve().parents[1]
COUNTDOWN = (ROOT / "examples" / "countdown.policy").read_text()
OWNER_RELEASE = (ROOT / "examples" / "owner_release.policy").read_text()

# `Ping` has only a conditional label, so a `Ping` with `c != R` carries no label at all and
# looks exactly like any other action's event to a label-reading objective. It is the policy
# that needs a hidden `@Ping` label.
QUIET = """
policy Quiet {
  id : String
  sort Color = { R, G, B }
  register c : Color

  event Ping[↓c]()
    well_formed true
  eventLabel Loud[↓c] matches Ping when c == R

  event Pong[↑c]()
    well_formed true
  eventLabel Pong[↑c] matches Pong when true

  formula G(Loud[↓c] implies F Pong[↑c])
}
"""

# Finite sorts only, so the explicit oracle is exact on all of them.
FINITE = {"Countdown": COUNTDOWN, "Hygiene": HYGIENE, "Quiet": QUIET}


def load(source: str):
    policy = check(parse_policy(source))
    return policy, compile_policy(policy)


__all__ = ["COUNTDOWN", "FINITE", "HYGIENE", "OWNER_RELEASE", "QUIET", "SMALL_CONFIRM",
           "load"]
