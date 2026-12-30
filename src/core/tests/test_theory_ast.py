"""M3: the typed theory AST — substitution, freshening, and smart constructors.

Backend-neutral by construction: nothing here imports Z3.
"""

from src.core import theory_ast as T
from src.core.sorts import INT
from src.parser.parse import parse
from src.parser.typecheck import check


def guard_of(body: str, locals_: str = "", decls: str = "", ports: str = "") -> T.Formula:
    # Every event needs an eventLabel, even a trivial one: only labels reach the formula.
    source = (f"policy P {{ id : String {decls} event E[{ports}]({locals_}) "
              f"well_formed {body} "
              f"eventLabel E[] matches E when true formula true }}")
    return check(parse(source)).event_table["E"].well_formed


def test_rename_freshens_every_variable():
    formula = guard_of("n > m", "n : Int, m : Int")
    renamed = T.rename(formula, "@1")
    assert {v.name for v in T.free_vars(renamed)} == {"n@1", "m@1"}


def test_rename_can_target_one_kind_only():
    formula = guard_of("a > n", decls="register a : Int", locals_="n : Int", ports="↓a")
    renamed = T.rename(formula, "@next", kinds=frozenset({T.LOCAL}))
    assert {v.name for v in T.free_vars(renamed)} == {"a", "n@next"}


def test_conjoin_and_disjoin_simplify_constants():
    p = T.Cmp(">", T.Var("n", INT), T.Const(0, INT))
    assert T.conjoin(T.TRUE, p) is p
    assert T.conjoin(T.FALSE, p) is T.FALSE
    assert T.disjoin(T.FALSE, p) is p
    assert T.disjoin(T.TRUE, p) is T.TRUE
    assert T.conjoin() is T.TRUE and T.disjoin() is T.FALSE


