"""M3: the Z3 lowering.

Z3 stays behind this package, so these are the only tests that import it directly. The
concrete-versus-symbolic differential lives in the top-level suite, because it crosses
this layer and `src.core.evaluate`.
"""

from decimal import Decimal

import pytest
from src.core import theory_ast as T
from src.core.sorts import BOOL, INT, Sort
from src.offlineProcessor.theory_z3 import (
    SatStatus,
    Z3Context,
    is_satisfiable,
    is_valid,
)
from src.parser.parse import parse
from src.parser.typecheck import check

CHANNEL = Sort("Channel", ("Wire", "ACH", "Internal"))


def guard_of(body: str, locals_: str = "", decls: str = "", ports: str = "") -> T.Formula:
    # Every event needs an eventLabel, even a trivial one: only labels reach the formula.
    source = (f"policy P {{ id : String {decls} event E[{ports}]({locals_}) "
              f"well_formed {body} "
              f"eventLabel E[] matches E when true formula true }}")
    return check(parse(source)).event_table["E"].well_formed


# --- lowering ---------------------------------------------------------------------


@pytest.mark.parametrize("body,locals_", [
    ("n > 1", "n : Int"),
    ("r >= 1.5", "r : Real"),
    ("b", "b : Bool"),
    ("not b", "b : Bool"),
    ('s == "x"', "s : String"),
    ("c == Wire", "c : Channel"),
    ("n in [1, 2, 3]", "n : Int"),
    ("c in [Wire, ACH]", "c : Channel"),
    ('s in re"a+b*"', "s : String"),
    ("n + 2 * n - 1 > 0", "n : Int"),
    ("n / 2 == 3", "n : Int"),
    ("n % 3 == 1", "n : Int"),
])
def test_every_construct_lowers_and_is_satisfiable(body, locals_):
    decls = "sort Channel = { Wire, ACH, Internal }" if "Channel" in locals_ else ""
    result = is_satisfiable(guard_of(body, locals_, decls))
    assert result.status is SatStatus.SAT, body


def test_contradiction_is_unsat():
    assert is_satisfiable(guard_of("n > 1 and n < 0", "n : Int")).status is SatStatus.UNSAT


def test_model_decodes_to_python_values():
    formula = guard_of(
        'n > 3 and r > 1.5 and s == "hi" and c == ACH and b',
        "n : Int, r : Real, s : String, c : Channel, b : Bool",
        decls="sort Channel = { Wire, ACH, Internal }",
    )
    model = is_satisfiable(formula).model
    assert isinstance(model["n"], int) and model["n"] > 3
    assert isinstance(model["r"], Decimal) and model["r"] > Decimal("1.5")
    assert model["s"] == "hi"
    assert model["c"] == "ACH"
    assert model["b"] is True


def test_is_valid_reports_validity_and_counterexamples():
    n = T.Var("n", INT)
    tautology = T.Or((T.Cmp(">", n, T.Const(0, INT)), T.Cmp("<=", n, T.Const(0, INT))))
    assert is_valid(tautology).status is SatStatus.SAT
    not_valid = is_valid(T.Cmp(">", n, T.Const(0, INT)))
    assert not_valid.status is SatStatus.UNSAT
    assert not_valid.model["n"] <= 0


def test_enum_sorts_are_reused_across_contexts():
    """Z3's context is process-wide; declaring one enum twice must not raise."""
    formula = T.Cmp("==", T.Var("c", CHANNEL), T.Const("Wire", CHANNEL))
    assert is_satisfiable(formula, context=Z3Context()).is_sat
    assert is_satisfiable(formula, context=Z3Context()).is_sat


def test_unknown_is_distinct_from_unsat():
    """A timeout must never be reported as a logical refutation."""
    x, y, z = (T.Var(n, INT) for n in "xyz")
    cube = lambda v: T.Arith("*", v, T.Arith("*", v, v, INT), INT)  # noqa: E731
    hard = T.And((
        T.Cmp(">", x, T.Const(0, INT)),
        T.Cmp(">", y, T.Const(0, INT)),
        T.Cmp(">", z, T.Const(0, INT)),
        T.Cmp("==", T.Arith("+", cube(x), cube(y), INT), cube(z)),
    ))
    result = is_satisfiable(hard, timeout_ms=50)
    assert result.status in (SatStatus.UNKNOWN, SatStatus.UNSAT)
    assert not result  # neither counts as acceptance
    if result.status is SatStatus.UNKNOWN:
        assert result.reason


def test_substitution_replaces_only_the_named_variables():
    formula = guard_of("n > m", "n : Int, m : Int")
    n = next(v for v in T.free_vars(formula) if v.name == "n")
    replaced = T.substitute(formula, {n: T.Const(5, INT)})
    assert {v.name for v in T.free_vars(replaced)} == {"m"}


def test_substitution_folds_a_bool_variable_into_a_constant():
    formula = guard_of("b and n > 0", "b : Bool, n : Int")
    b = next(v for v in T.free_vars(formula) if v.name == "b")
    assert is_satisfiable(T.substitute(formula, {b: T.Const(False, BOOL)})).status \
        is SatStatus.UNSAT


def test_existential_closure_hides_the_bound_variable():
    formula = guard_of("n > m", "n : Int, m : Int")
    n = next(v for v in T.free_vars(formula) if v.name == "n")
    closed = Z3Context().exists([n], formula)
    assert "n" not in {d.name() for d in _free_consts(closed)}


def _free_consts(expr):
    import z3

    seen, stack, out = set(), [expr], []
    while stack:
        node = stack.pop()
        if node.get_id() in seen:
            continue
        seen.add(node.get_id())
        if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            out.append(node.decl())
        stack.extend(node.children())
    return out


