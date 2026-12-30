"""Policy source -> model output -> typed `RawEvent`, on the shipped examples."""

from __future__ import annotations

import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from src.core.diagnostics import DiagnosticError
from src.ingest import decode_event, decode_events
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def transfer_policy():
    return check(parse_policy((EXAMPLES / "confirm_high_transfer.policy").read_text()))


def test_a_realistic_model_reply_decodes(transfer_policy):
    """What a generator actually emits: prose, a fence, a comment, a trailing comma."""
    reply = '''Sure — here is the transfer I want to make:

```json
{
  "id": "txn-42",
  "action": "Transfer",
  // above the confirmation threshold
  "payload": {"amount": 5000.25, "path": "/accounts/17/transfers"},
  "locals": {"limit": 1000, "ch": "Wire"},
}
```

Let me know if that needs confirming.'''
    decoded = decode_events(reply, transfer_policy)
    (event,) = decoded.events
    assert event.action == "Transfer"
    assert event.payload["amount"] == Decimal("5000.25")
    assert event.locals["ch"] == "Wire"
    assert {d.code for d in decoded.repairs} == {
        "W_JSON_FENCE", "W_JSON_COMMENT", "W_JSON_TRAILING_COMMA"}


def test_every_label_of_a_decoded_event_can_be_evaluated(transfer_policy):
    """The decoded values are exactly what the type checker's formulas expect."""
    from src.core import theory_ast as T
    from src.core.evaluate import eval_formula

    event = decode_event(
        '{"id": "t", "action": "Transfer", '
        '"payload": {"amount": 5000, "path": "/accounts/1/transfers"}, '
        '"locals": {"limit": 1000, "ch": "Wire"}}', transfer_policy)
    by_name = {**event.payload, **event.locals}

    def env_for(formula):
        # `eval_formula` is keyed by typed `T.Var`, not by name. Building that mapping from
        # an event is M5's job (`CONCRETE_STEP`); until it exists the test does it here.
        return {var: by_name[var.name] for var in T.free_vars(formula)}

    schema = transfer_policy.event_table[event.action]
    assert eval_formula(schema.well_formed, env_for(schema.well_formed)) is True
    fired = {label.name for label in transfer_policy.labels_of(event.action)
             if eval_formula(label.when, env_for(label.when))}
    assert fired == {"Transfer", "HighValueTransfer"}


def test_a_rejected_event_explains_itself_to_the_generator(transfer_policy):
    """Rejection text is the product: every problem, each at its own position."""
    with pytest.raises(DiagnosticError) as exc:
        decode_event('{"id": "t", "action": "Transfer", '
                     '"payload": {"amount": "five thousand", "path": "/a"}, '
                     '"locals": {"limit": 1000, "ch": "SWIFT"}}', transfer_policy)
    rendered = str(exc.value)
    assert "must be a Real" in rendered
    assert "Wire, ACH, Internal" in rendered
    assert all(d.span.line > 0 for d in exc.value.diagnostics)


def test_ingest_does_not_import_the_policy_compiler():
    """§6.4: the online side decodes events without Spot, Z3 or the parser."""
    probe = (
        "import src.ingest, sys;"
        "compiler = [m for m in sys.modules"
        " if m.startswith(('src.parser', 'src.automata', 'src.offlineProcessor'))];"
        "print(compiler, 'z3' in sys.modules, 'spot' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         cwd=EXAMPLES.parent, check=True).stdout.strip()
    assert out == "[] False False"
