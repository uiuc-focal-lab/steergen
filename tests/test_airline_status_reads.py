"""airline_reservation reads flight statuses only under O.

`benchmark/tau2/airline.py` gives a reservation's sequence the flight statuses the agent was
shown before that reservation (they are replayed after `reservation_shown`, out of their
order in the conversation). That is exact only while every rule asks whether a status was
*ever* shown (`O`): no call on the reservation can be accepted before it was shown, so no
rule could have read the status earlier. A rule that reads a status under S, Y or U would
see the replayed order; this test fails before such a rule ships.
"""

import re
from pathlib import Path

POLICY = (Path(__file__).resolve().parents[1]
          / "policies" / "tau2" / "airline" / "airline_reservation.policy")


def test_status_letters_are_read_only_under_once():
    source = POLICY.read_text()
    code = "\n".join(line.split("//")[0] for line in source.splitlines())
    formula = code.split("formula", 1)[1]
    letters = re.findall(r"eventLabel\s+(\w+)\[[^\]]*\]\s+matches\s+segment_status_shown", code)
    assert letters, "no status letters found"
    for letter in letters:
        uses = len(re.findall(rf"\b{letter}\[", formula))
        once = len(re.findall(rf"\bO\s+{letter}\[", formula))
        assert uses == once, f"{letter} is read outside O ({uses - once} of {uses} uses)"
