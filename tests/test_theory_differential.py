"""High-level: the same checked AST evaluated in Python must agree with Z3.

This is the test that stops a guard meaning one thing when a committed event is replayed
and another when a completion is searched for. It lives here rather than beside either
implementation because it is exactly a claim about the two of them together.
"""

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from src.core import theory_ast as T
from src.core.evaluate import eval_formula
from src.core.regex import matches as regex_matches
from src.core.regex import parse_regex
from src.core.sorts import BOOL, INT, REAL, STRING, Sort
from src.offlineProcessor.theory_z3 import SatStatus, is_satisfiable
from src.parser.parse import parse
from src.parser.typecheck import check

CHANNEL = Sort("Channel", ("Wire", "ACH", "Internal"))


def guard_of(body: str, locals_: str = "", decls: str = "", ports: str = "") -> T.Formula:
    # Every event needs an eventLabel, even a trivial one: only labels reach the formula.
    source = (f"policy P {{ id : String {decls} event E[{ports}]({locals_}) "
              f"well_formed {body} "
              f"eventLabel E[] matches E when true formula true }}")
    return check(parse(source)).event_table["E"].well_formed


def ground(formula: T.Formula, env: dict[T.Var, object]) -> T.Formula:
    """Replace every variable by a constant, so the result is closed."""
    return T.substitute(formula, {v: T.Const(value, v.sort) for v, value in env.items()})


def z3_says_true(formula: T.Formula) -> bool:
    """For a closed formula, satisfiable and true are the same thing."""
    result = is_satisfiable(formula)
    assert result.status is not SatStatus.UNKNOWN
    return result.is_sat


def test_model_satisfies_the_formula_when_evaluated_concretely():
    """A decoded model is a witness only if the concrete evaluator agrees it is one."""
    formula = guard_of("n > 3 and n < 10 and n % 2 == 0", "n : Int")
    model = is_satisfiable(formula).model
    env = {v: model[v.name] for v in T.free_vars(formula)}
    assert eval_formula(formula, env) is True


VALUES = {
    INT: st.integers(min_value=-20, max_value=20),
    REAL: st.decimals(min_value=-20, max_value=20, places=2, allow_nan=False,
                      allow_infinity=False),
    BOOL: st.booleans(),
    STRING: st.text(alphabet="ab/0123456789", max_size=6),
    CHANNEL: st.sampled_from(CHANNEL.members),
}

GUARDS = [
    ("n > 3 and n < 10", "n : Int", ""),
    ("n + 2 * n - 1 >= 0", "n : Int", ""),
    ("n / 3 == 2", "n : Int", ""),
    ("n % 4 == 1", "n : Int", ""),
    ("-n > 0", "n : Int", ""),
    ("r >= 1.5 or r < -2.25", "r : Real", ""),
    ("r + 1.5 > n", "n : Int, r : Real", ""),
    ("n in [1, 2, 3]", "n : Int", ""),
    ("n not in [1, 2]", "n : Int", ""),
    ("b or n > 0", "b : Bool, n : Int", ""),
    ("b == (n > 0)", "b : Bool, n : Int", ""),
    ("not (b and n > 0)", "b : Bool, n : Int", ""),
    ('s == "ab"', "s : String", ""),
    ('s in re"a+b*"', "s : String", ""),
    ('s not in re"[0-9]+"', "s : String", ""),
    ('s in re"/a/[0-9]+" or s == "b"', "s : String", ""),
    ("c in [Wire, ACH]", "c : Channel", "sort Channel = { Wire, ACH, Internal }"),
    ("c == Internal or n > 5", "c : Channel, n : Int",
     "sort Channel = { Wire, ACH, Internal }"),
]


@pytest.mark.parametrize("body,locals_,decls", GUARDS)
@settings(max_examples=40, deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(data=st.data())
def test_concrete_evaluation_agrees_with_z3(body, locals_, decls, data):
    formula = guard_of(body, locals_, decls)
    env = {v: data.draw(VALUES[v.sort]) for v in sorted(T.free_vars(formula),
                                                        key=lambda v: v.name)}
    assert eval_formula(formula, env) == z3_says_true(ground(formula, env)), (body, env)


@given(st.integers(min_value=-50, max_value=50))
@settings(max_examples=60, deadline=None)
def test_integer_division_and_modulo_agree_with_z3(value):
    """Python floors and Z3 is Euclidean; with a positive literal divisor they coincide."""
    for body in ("n / 3 == 2", "n % 3 == 1", "n / 7 == -1", "n % 7 == 5"):
        formula = guard_of(body, "n : Int")
        env = {next(iter(T.free_vars(formula))): value}
        assert eval_formula(formula, env) == z3_says_true(ground(formula, env)), (body, value)



# --- regex: the same membership decided by Python and by Z3 ---

PATTERNS = ["a+b*", "[0-9]+", "/a/[0-9]+", "a|bc", "x{2,3}", "[^0-9]+", "(ab)+", "a.c",
            r"a\.c", r"\d{2}", "(a|b)*c"]


@pytest.mark.parametrize("pattern", PATTERNS)
@given(text=st.text(alphabet="ab/.c0123456789", max_size=6))
@settings(max_examples=40, deadline=None)
def test_regex_membership_agrees_between_python_and_z3(pattern, text):
    regex = parse_regex(pattern)
    formula = T.InRegex(T.Const(text, STRING), regex, pattern)
    assert regex_matches(regex, text) == z3_says_true(formula), (pattern, text)




def test_a_string_that_looks_like_an_escape_means_itself_to_z3():
    """`z3.StringVal` would read `x\\u{41}` as `xA`; values reach Z3 as code points instead,
    so the concrete evaluator and Z3 agree on text the model wrote."""
    import z3
    from src.offlineProcessor.theory_z3 import Z3Context, string_of, string_val
    text = "x\\u{41}"
    assert string_of(string_val(text)) == text
    assert z3.is_false(z3.simplify(string_val(text) == string_val("xA")))
    formula = T.Cmp("==", T.Const(text, STRING), T.Const("xA", STRING))
    assert z3.is_false(z3.simplify(Z3Context().formula(formula)))
    back = z3.parse_smt2_string(f"(assert (= s {string_val(text).sexpr()}))",
                                decls={"s": z3.String("s")})
    assert [string_of(c) for c in back[0].children() if z3.is_string_value(c)] == [text]
