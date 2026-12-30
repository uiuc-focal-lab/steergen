"""M3: concrete evaluation of the typed theory AST."""

import pytest
from src.core import theory_ast as T
from src.core.evaluate import EvaluationError, eval_formula, eval_term
from src.core.sorts import Sort
from src.parser.parse import parse
from src.parser.typecheck import check

CHANNEL = Sort("Channel", ("Wire", "ACH", "Internal"))


def guard_of(body: str, locals_: str = "", decls: str = "", ports: str = "") -> T.Formula:
    # Every event needs an eventLabel, even a trivial one: only labels reach the formula.
    source = (f"policy P {{ id : String {decls} event E[{ports}]({locals_}) "
              f"well_formed {body} "
              f"eventLabel E[] matches E when true formula true }}")
    return check(parse(source)).event_table["E"].well_formed


def test_unbound_variable_is_an_error():
    with pytest.raises(EvaluationError):
        eval_formula(guard_of("n > 0", "n : Int"), {})


def test_value_of_the_wrong_python_type_is_an_error():
    formula = guard_of("n > 0", "n : Int")
    n = next(iter(T.free_vars(formula)))
    with pytest.raises(EvaluationError):
        eval_formula(formula, {n: "not an int"})


def test_enum_value_outside_the_sort_is_an_error():
    with pytest.raises(EvaluationError):
        eval_term(T.Var("c", CHANNEL), {T.Var("c", CHANNEL): "Nope"})


