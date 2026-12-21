"""M14.1 — list persistent variables in the language: syntax, typing, printing.

`list L : S[k]` declares a list of fixed capacity k; `+L` is the only port that writes it;
`e in L` / `e not in L` read it anywhere, without a port. There is no unbounded form.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from lark import Lark
from src.core import theory_ast as T
from src.core.diagnostics import DiagnosticError
from src.core.evaluate import eval_formula
from src.core.policy import PolicyView, slot, uses_lists
from src.core.ports import EXTEND
from src.core.theory_pretty import render
from src.parser import pretty
from src.parser.parse import parse
from src.parser.typecheck import MAX_LIST_CAPACITY, check

GRAMMAR = (Path(__file__).parents[1] / "src" / "parser" / "grammar.lark").read_text()

POLICY = """policy Bank {
  id : String
  register user : String
  list checked : String[2]
  event login[↓user]() well_formed true
  eventLabel Login[↓user] matches login when true
  event check[+checked]() well_formed true
  eventLabel Check[+checked] matches check when true
  event transfer[↑user](local dest : String)
    well_formed dest != ""
  eventLabel Transfer[↑user] matches transfer when dest in checked
  eventLabel Unchecked[↑user] matches transfer when dest not in checked
  formula G(Transfer[↑user] implies O Login[↓user]) and G not Unchecked[↑user]
}"""


def codes(source: str) -> set[str]:
    with pytest.raises(DiagnosticError) as err:
        check(parse(source))
    return set(err.value.codes)


def with_body(body: str, formula: str = "true") -> str:
    return "policy P { id : String\n" + body + "\n  formula " + formula + "\n}"


# --- syntax ----------------------------------------------------------------------------


def test_a_list_policy_checks():
    policy = check(parse(POLICY))
    assert policy.lists == (("checked", T.STRING, 2),)
    assert uses_lists(policy) and uses_lists(PolicyView.of(policy))
    ports = policy.event_table["check"].signature.ports
    assert [(p.mode, p.register) for p in ports] == [(EXTEND, "checked")]


def test_a_policy_without_lists_is_not_on_the_list_channel():
    source = (Path(__file__).parents[1] / "examples" / "open_close.policy").read_text()
    policy = check(parse(source))
    assert policy.lists == () and not uses_lists(policy)
    assert not uses_lists(PolicyView.of(policy))


@pytest.mark.parametrize("spelling", ["+checked", "⊕checked", "extend checked"])
def test_every_spelling_of_the_extend_port(spelling):
    source = POLICY.replace("event check[+checked]", f"event check[{spelling}]")
    policy = check(parse(source))
    assert policy.event_table["check"].signature.ports[0].mode == EXTEND


def test_the_printer_round_trips():
    once = pretty.policy(parse(POLICY))
    assert pretty.policy(parse(once)) == once
    assert "list checked : String[2]" in once and "+checked" in once
    assert "(dest in checked)" in once and "(dest not in checked)" in once


@pytest.mark.parametrize("start,src", [
    ("policy", POLICY),
    ("texpr", "dest in checked"),
    ("texpr", "dest not in checked and x in [a, b] or y in re\"a.*\""),
])
def test_lalr_and_earley_agree(start, src):
    lalr = Lark(GRAMMAR, start=start, parser="lalr")
    earley = Lark(GRAMMAR, start=start, parser="earley", ambiguity="explicit")
    assert lalr.parse(src) is not None
    assert "_ambig" not in earley.parse(src).pretty()


def test_regex_membership_still_lexes_after_in():
    tree = Lark(GRAMMAR, start="texpr", parser="lalr").parse('x in re"a.*"')
    assert "regex_lit" in tree.pretty()


@pytest.mark.parametrize("declaration", [
    "list checked : String",           # no capacity: an unbounded list cannot be written
    "list checked : String[]",
    "list checked : String[k]",
    "list checked : String[1.5]",
])
def test_only_a_literal_capacity_parses(declaration):
    with pytest.raises(DiagnosticError) as err:
        parse(with_body("  " + declaration))
    assert err.value.codes == ("E_PARSE",)


# --- typing ----------------------------------------------------------------------------


@pytest.mark.parametrize("capacity", [0, MAX_LIST_CAPACITY + 1, 100])
def test_capacity_out_of_range(capacity):
    assert "E_LIST_CAPACITY" in codes(with_body(f"  list l : Int[{capacity}]"))


@pytest.mark.parametrize("capacity", [1, MAX_LIST_CAPACITY])
def test_capacity_in_range(capacity):
    body = (f"  list l : Int[{capacity}]\n"
            "  event e[+l]() well_formed true\n"
            "  eventLabel E[+l] matches e when true")
    assert check(parse(with_body(body))).lists[0][2] == capacity


def test_extend_on_a_register_is_a_port_kind_error():
    body = ("  register r : Int\n"
            "  event e[+r]() well_formed true\n"
            "  eventLabel E[+r] matches e when true")
    assert "E_PORT_KIND" in codes(with_body(body))


@pytest.mark.parametrize("port", ["↓l", "↑l"])
def test_bind_or_use_on_a_list_is_a_port_kind_error(port):
    body = ("  list l : Int[2]\n"
            f"  event e[{port}]() well_formed true\n"
            f"  eventLabel E[{port}] matches e when true")
    assert "E_PORT_KIND" in codes(with_body(body))


def test_extend_twice_in_one_event():
    body = ("  list l : Int[2]\n"
            "  event e[+l, +l]() well_formed true\n"
            "  eventLabel E[+l] matches e when true")
    assert "E_DUPLICATE_PORT" in codes(with_body(body))


def test_extend_an_undeclared_list():
    body = ("  event e[+nope]() well_formed true\n"
            "  eventLabel E[] matches e when true")
    assert "E_UNKNOWN_REGISTER" in codes(with_body(body))


def test_membership_in_an_undeclared_list():
    body = ("  event e[](local x : Int) well_formed x in nope\n"
            "  eventLabel E[] matches e when true")
    assert "E_UNKNOWN_NAME" in codes(with_body(body))


def test_membership_needs_the_element_sort():
    body = ("  list l : Int[2]\n"
            "  event e[](local x : String) well_formed x in l\n"
            "  eventLabel E[] matches e when true")
    assert "E_SORT_MISMATCH" in codes(with_body(body))


def test_a_register_is_not_tested_against_a_list_in_v1():
    body = ("  register r : Int\n"
            "  list l : Int[2]\n"
            "  event e[↓r]() well_formed r in l\n"
            "  eventLabel E[↓r] matches e when true")
    assert "E_REG_REG_COMPARE" in codes(with_body(body))


def test_a_list_and_a_register_share_a_namespace():
    body = ("  register l : Int\n"
            "  list l : Int[2]\n"
            "  event e[↓l]() well_formed true\n"
            "  eventLabel E[↓l] matches e when true")
    assert "E_DUPLICATE_NAME" in codes(with_body(body))


def test_id_is_reserved_for_lists_too():
    assert "E_RESERVED_NAME" in codes(with_body("  list id : String[2]"))


def test_a_list_is_readable_without_a_port():
    body = ("  list l : Int[2]\n"
            "  event put[+l]() well_formed true\n"
            "  eventLabel Put[+l] matches put when true\n"
            "  event get[](local x : Int) well_formed x in l\n"
            "  eventLabel Get[] matches get when x not in l")
    policy = check(parse(with_body(body, "F Get[]")))
    wf = policy.event_table["get"].well_formed
    assert isinstance(wf, T.InList) and wf.lst.kind == T.LIST


# --- the theory node -------------------------------------------------------------------


def test_membership_evaluates_over_the_stored_tuple():
    lst = T.Var("l", T.INT, T.LIST)
    x = T.Var("x", T.INT, T.LOCAL)
    node = T.InList(x, lst)
    assert eval_formula(node, {x: 2, lst: (1, 2)})
    assert not eval_formula(node, {x: 3, lst: (1, 2)})
    assert not eval_formula(node, {x: 1, lst: ()})          # empty list: false
    assert render(node) == "x in l" and render(T.Not(node)) == "not x in l"
    assert T.free_vars(node) == {x, lst}


def test_slot_names_cannot_clash_with_declared_names():
    assert slot("checked", 0) == "checked#0"
    with pytest.raises(DiagnosticError):
        parse(with_body("  register checked#0 : Int"))


# --- F3: len(L), ?L, last(L), prev(L) ------------------------------------------------------

READS = """policy Bags {
  id : String
  list bags : Int[3]
  event shown[+bags]() well_formed true
  eventLabel Shown[+bags] matches shown when true
  event update[+bags](local paid : Int)
    well_formed ?bags and (len(bags) < 2 or last(bags) >= prev(bags) + 0 * paid)
  eventLabel Update[+bags] matches update when true
  eventLabel Grew[+bags] matches update when len(bags) >= 2 and paid > 0
  event ask[](local n : Int) well_formed n <= last(bags)
  eventLabel Ask[] matches ask when true
  formula G(Update[+bags] implies O Shown[+bags])
}"""


def test_list_reads_check_and_print():
    policy = check(parse(READS.replace("last(bags) >= prev(bags) + 0 * paid",
                                       "last(bags) >= paid")))
    wf = policy.event_table["update"].well_formed
    reads = T.list_reads(wf)
    assert {type(r) for r in reads} == {T.ListLen, T.ListLast}
    assert render(wf) == "len(bags) > 0 and (len(bags) < 2 or last(bags) >= paid)"
    ask = policy.event_table["ask"].well_formed
    assert render(ask) == "n <= last(bags)"


def test_list_read_names_stay_free_as_locals():
    """`prev` is a local in sasquatch_exam: the functions are not keywords."""
    source = with_body("  list l : Int[2]\n  event e[+l](local prev : Bool, local len : Int)\n"
                       "    well_formed prev and len == len(l) and last(l) == len\n"
                       "  eventLabel E[+l] matches e when true", "G E[+l]")
    policy = check(parse(source))
    assert render(policy.event_table["e"].well_formed) == \
        "prev and len == len(l) and last(l) == len"


def test_last_and_prev_count_as_registers_in_a_comparison():
    assert "E_REG_REG_COMPARE" in codes(READS)                   # last(bags) >= prev(bags)
    assert "E_REG_REG_COMPARE" in codes(with_body(
        "  register r : Int\n  list l : Int[2]\n  event e[↓r, +l]() well_formed r == last(l)\n"
        "  eventLabel E[↓r, +l] matches e when true", "G E[↓r, +l]"))
    assert "E_REG_REG_COMPARE" in codes(with_body(
        "  list l : Int[2]\n  list m : Int[2]\n  event e[+l](local x : Int)\n"
        "    well_formed last(l) in m\n  eventLabel E[+l] matches e when true", "G E[+l]"))


def test_len_is_not_a_register():
    source = with_body("  register r : Int\n  list l : Int[2]\n"
                       "  event e[↓r, +l]() well_formed r >= len(l)\n"
                       "  eventLabel E[↓r, +l] matches e when true", "G E[↓r, +l]")
    check(parse(source))


@pytest.mark.parametrize("expr", ["first(l) == 1", "last(nope) == 1", "?nope"])
def test_unknown_list_function_or_list(expr):
    source = with_body("  list l : Int[2]\n  event e[+l]() well_formed " + expr +
                       "\n  eventLabel E[+l] matches e when true", "G E[+l]")
    assert "E_UNKNOWN_NAME" in codes(source)


def test_list_reads_sort_check():
    source = with_body("  list l : String[2]\n  event e[+l]() well_formed last(l) > 1\n"
                       "  eventLabel E[+l] matches e when true", "G E[+l]")
    assert codes(source) & {"E_NOT_NUMERIC", "E_SORT_MISMATCH"}


@pytest.mark.parametrize("src", ["last(l) >= x", "?l and len(l) < 2 or prev(l) == 3",
                                 "not ?l"])
def test_lalr_and_earley_agree_on_list_reads(src):
    lalr = Lark(GRAMMAR, start="texpr", parser="lalr")
    earley = Lark(GRAMMAR, start="texpr", parser="earley", ambiguity="explicit")
    assert lalr.parse(src) is not None
    assert "_ambig" not in earley.parse(src).pretty()


def test_list_reads_printer_round_trips():
    source = READS.replace("last(bags) >= prev(bags) + 0 * paid", "last(bags) >= paid")
    once = pretty.policy(parse(source))
    assert pretty.policy(parse(once)) == once
    assert "?bags" in once and "len(bags)" in once and "last(bags)" in once


def test_list_reads_evaluate_with_kleene_logic():
    from src.core.evaluate import Undefined
    lst = T.Var("l", T.INT, T.LIST)
    x = T.Var("x", T.INT)
    last, prev, length = T.ListLast(lst, 0, T.INT), T.ListLast(lst, 1, T.INT), T.ListLen(lst)
    short = T.Cmp("<", length, T.Const(2, T.INT))
    guarded = T.Or((T.Cmp("==", prev, x), short))          # the deciding operand comes last
    env = {lst: (4,), x: 4}
    assert eval_formula(T.Cmp("==", last, x), env)
    assert eval_formula(guarded, env)                       # true whatever prev would be
    assert not eval_formula(T.And((T.Cmp("==", prev, x), T.Not(short))), env)
    with pytest.raises(Undefined):
        eval_formula(T.Cmp("==", prev, x), env)
    with pytest.raises(Undefined):
        eval_formula(T.Not(T.Cmp("==", prev, x)), env)
    assert eval_formula(T.Cmp("==", prev, x), {lst: (4, 5), x: 4})
    assert eval_formula(T.Cmp("==", length, T.Const(0, T.INT)), {lst: ()})


def test_list_reads_round_trip_through_the_codec():
    from src.artifact.codec import Sorts, formula_from, formula_to
    policy = check(parse(READS.replace("last(bags) >= prev(bags) + 0 * paid",
                                       "last(bags) >= paid")))
    for formula in (policy.event_table["update"].well_formed,
                    policy.event_table["ask"].well_formed):
        assert formula_from(formula_to(formula), Sorts({})) == formula
