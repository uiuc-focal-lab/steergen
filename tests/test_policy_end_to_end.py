"""High-level: policy source through to a satisfiable guard and a checked witness."""

from decimal import Decimal

from src.core import theory_ast as T
from src.core.evaluate import eval_formula
from src.offlineProcessor.theory_z3 import is_satisfiable
from src.parser.parse import parse
from src.parser.typecheck import check


def test_example_policy_guards_are_satisfiable_and_agree(example_source):
    checked = check(parse(example_source))
    transfer = checked.event_table["Transfer"].well_formed
    result = is_satisfiable(transfer)
    assert result.is_sat
    env = {v: result.model[v.name] for v in T.free_vars(transfer)}
    assert eval_formula(transfer, env) is True


def test_example_label_distinguishes_triggering_events(example_source):
    """A legal low-value transfer must not receive the HighValueTransfer label."""
    checked = check(parse(example_source))
    when = checked.label_table["HighValueTransfer"].when
    amount = next(v for v in T.free_vars(when) if v.name == "amount")
    limit = next(v for v in T.free_vars(when) if v.name == "limit")
    assert eval_formula(when, {amount: Decimal(100), limit: Decimal(10)}) is True
    assert eval_formula(when, {amount: Decimal(5), limit: Decimal(10)}) is False
