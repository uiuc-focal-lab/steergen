"""M2: name resolution, sorts, port signatures, and fragment classification.

Tests assert on diagnostic *codes*, never on message text: the codes are the contract.
"""

import pytest
from src.core import theory_ast as T
from src.core.diagnostics import (
    E_AMBIGUOUS_NAME,
    E_DIV_BY_ZERO,
    E_DUPLICATE_NAME,
    E_DUPLICATE_PORT,
    E_NOT_LINEAR,
    E_NOT_NUMERIC,
    E_NOT_REGULAR,
    E_PORT_SIGNATURE,
    E_REG_REG_COMPARE,
    E_REGISTER_NOT_IN_PORTS,
    E_SORT_ALIAS_CYCLE,
    E_SORT_MISMATCH,
    E_UNKNOWN_ACTION,
    E_UNKNOWN_NAME,
    E_UNKNOWN_PROPOSITION,
    E_UNKNOWN_REGISTER,
    E_UNKNOWN_SORT,
    W_EVENT_WITHOUT_LABEL,
    DiagnosticError,
)
from src.core.sorts import REAL, STRING, Sort
from src.parser.fragment import Fragment
from src.parser.parse import parse
from src.parser.typecheck import PortSignature, check


def check_source(source: str):
    return check(parse(source))


def codes_for(source: str) -> tuple[str, ...]:
    with pytest.raises(DiagnosticError) as excinfo:
        check_source(source)
    return excinfo.value.codes


def guard(body: str, *, decls: str = "", locals_: str = "", ports: str = "") -> str:
    """A one-event policy. The trivial eventLabel is mandatory, so it is always present."""
    return (f"policy P {{ id : String {decls} event E[{ports}]({locals_}) "
            f"well_formed {body} "
            f"eventLabel E[] matches E when true formula true }}")


# --- the example -----------------------------------------------------------------


def test_example_checks(example_source):
    checked = check_source(example_source)
    assert checked.name == "ConfirmHighTransfer"
    assert checked.fragment is Fragment.FUTURE_ONLY
    assert checked.register_sorts == {"amount": REAL, "path": STRING}


def test_alias_sorts_are_transparent(example_source):
    """`sort Money = Real` means the register really is a Real."""
    assert check_source(example_source).register_sorts["amount"] is REAL


def test_enum_sorts_are_nominal(example_source):
    checked = check_source(example_source)
    channel = dict(checked.sorts)["Channel"]
    assert channel == Sort("Channel", ("Wire", "ACH", "Internal"))
    assert channel != Sort("Other", ("Wire", "ACH", "Internal"))


def test_alphabet_is_exactly_the_declared_labels(example_source):
    checked = check_source(example_source)
    assert checked.propositions == {"Transfer", "Confirmed", "HighValueTransfer"}


def test_a_trivial_label_carries_a_true_guard(example_source):
    assert check_source(example_source).label_table["Confirmed"].when == T.TRUE


def test_an_event_may_carry_several_labels(example_source):
    """Transfer is labelled both unconditionally and by its high-value condition."""
    names = {label.name for label in check_source(example_source).labels_of("Transfer")}
    assert names == {"Transfer", "HighValueTransfer"}


def test_an_unlabelled_event_is_legal_but_warned():
    """Only labels reach the formula, so an unlabelled event is invisible: legal, but warned."""
    policy = check_source("policy P { id : String event E[]() well_formed true formula true }")
    assert [d.code for d in policy.warnings] == [W_EVENT_WITHOUT_LABEL]


def test_the_missing_label_warning_spells_out_the_fix():
    policy = check_source("policy P { id : String register r : Int event E[↓r]() well_formed true "
                          "formula true }")
    diagnostic = next(d for d in policy.warnings if d.code == W_EVENT_WITHOUT_LABEL)
    assert any("eventLabel E[↓r] matches E when true" in note
               for note in diagnostic.notes)


def test_an_event_and_its_label_may_share_a_name():
    """`eventLabel Confirmed[] matches Confirmed` is the natural spelling, not a clash."""
    checked = check_source(
        "policy P { id : String event E[]() well_formed true "
        "eventLabel E[] matches E when true formula E[] }")
    assert checked.propositions == {"E"}
    assert checked.event_table["E"].name == checked.label_table["E"].name


# --- declarations ------------------------------------------------------------------


def test_duplicate_names_are_rejected():
    assert E_DUPLICATE_NAME in codes_for(
        "policy P { id : String register r : Int register r : Int formula true }")


def test_predeclared_sorts_cannot_be_redefined():
    assert E_DUPLICATE_NAME in codes_for("policy P { id : String sort Int = Real formula true }")


def test_unknown_sort_is_reported():
    assert E_UNKNOWN_SORT in codes_for("policy P { id : String register r : Nope formula true }")


def test_sort_alias_cycles_are_detected():
    assert E_SORT_ALIAS_CYCLE in codes_for(
        "policy P { id : String sort A = B sort B = A formula true }")


def test_enum_constant_in_two_sorts_is_ambiguous():
    assert E_AMBIGUOUS_NAME in codes_for(
        "policy P { id : String sort A = { X } sort B = { X } formula true }")


def test_unknown_register_in_a_port_list():
    assert E_UNKNOWN_REGISTER in codes_for(
        "policy P { id : String event E[↓missing]() well_formed true formula true }")


def test_duplicate_port_is_rejected():
    assert E_DUPLICATE_PORT in codes_for(
        "policy P { id : String register r : Int event E[↓r, ↓r]() well_formed true formula true }")


def test_label_matching_an_unknown_event():
    assert E_UNKNOWN_ACTION in codes_for(
        "policy P { id : String eventLabel C[] matches Nope when true formula true }")


def test_label_cannot_declare_ports_its_event_lacks():
    assert E_PORT_SIGNATURE in codes_for(
        "policy P { id : String register r : Int event E[]() well_formed true "
        "eventLabel C[↓r] matches E when true formula C[↓r] }")


# --- name resolution -----------------------------------------------------------------


def test_unknown_name_in_a_guard():
    assert E_UNKNOWN_NAME in codes_for(guard("nope > 1"))


def test_register_outside_the_port_list_gets_its_own_diagnostic():
    """A register exists but was not declared accessible: that is a different mistake."""
    assert E_REGISTER_NOT_IN_PORTS in codes_for(
        guard("r > 1", decls="register r : Int"))


def test_register_in_the_port_list_resolves():
    checked = check_source(guard("r > 1", decls="register r : Int", ports="↓r"))
    guard_ast = checked.event_table["E"].well_formed
    assert {v.kind for v in T.free_vars(guard_ast)} == {T.REGISTER}


def test_local_and_register_clash_is_ambiguous():
    assert E_AMBIGUOUS_NAME in codes_for(
        guard("r > 1", decls="register r : Int", locals_="r : Int", ports="↓r"))


def test_enum_constants_resolve_to_their_sort():
    checked = check_source(guard("c == Wire", decls="sort Ch = { Wire, ACH }",
                                 locals_="c : Ch"))
    cmp_node = checked.event_table["E"].well_formed
    assert isinstance(cmp_node, T.Cmp) and cmp_node.right.value == "Wire"


def test_true_and_false_are_predeclared():
    assert check_source(guard("true"))
    assert check_source(guard("false or true"))


# --- sorts ----------------------------------------------------------------------------


def test_order_comparison_needs_numbers():
    assert E_NOT_NUMERIC in codes_for(guard('s < "a"', locals_="s : String"))


def test_equality_needs_matching_sorts():
    assert E_SORT_MISMATCH in codes_for(
        guard('n == s', locals_="n : Int, s : String"))


def test_int_promotes_to_real():
    checked = check_source(guard("r > 1", locals_="r : Real"))
    assert isinstance(checked.event_table["E"].well_formed, T.Cmp)


def test_bool_equality_becomes_an_equivalence():
    checked = check_source(guard("b == true", locals_="b : Bool"))
    assert isinstance(checked.event_table["E"].well_formed, T.Or)


def test_guard_must_be_bool():
    assert E_SORT_MISMATCH in codes_for(guard("1 + 1", locals_="n : Int"))


def test_and_needs_bool_operands():
    assert E_SORT_MISMATCH in codes_for(guard("n and true", locals_="n : Int"))


# --- membership and regex ---------------------------------------------------------------


def test_membership_list_must_be_homogeneous():
    assert E_SORT_MISMATCH in codes_for(guard('n in [1, "a"]', locals_="n : Int"))


def test_membership_list_must_not_be_empty():
    """The grammar requires one element, so an empty list is a parse error, not a type one."""
    from src.core.diagnostics import E_PARSE
    assert E_PARSE in codes_for(guard("n in []", locals_="n : Int"))


def test_membership_rejects_bool():
    assert E_SORT_MISMATCH in codes_for(guard("b in [true]", locals_="b : Bool"))


def test_membership_lowers_to_inset():
    checked = check_source(guard("n in [1, 2]", locals_="n : Int"))
    node = checked.event_table["E"].well_formed
    assert isinstance(node, T.InSet) and len(node.values) == 2


def test_negated_membership_lowers_to_not():
    checked = check_source(guard("n not in [1]", locals_="n : Int"))
    assert isinstance(checked.event_table["E"].well_formed, T.Not)


def test_regex_membership_needs_a_string():
    assert E_SORT_MISMATCH in codes_for(guard('n in re"a+"', locals_="n : Int"))


@pytest.mark.parametrize("pattern", [r"(?=a)", r"(a)\1", "^a", "a$", r"\ba"])
def test_non_regular_patterns_are_rejected(pattern):
    assert E_NOT_REGULAR in codes_for(guard(f's in re"{pattern}"', locals_="s : String"))


def test_regex_membership_lowers_to_inregex():
    checked = check_source(guard('s in re"a+"', locals_="s : String"))
    assert isinstance(checked.event_table["E"].well_formed, T.InRegex)


# --- linearity and the register rule ------------------------------------------------------


def test_nonlinear_multiplication_is_rejected():
    assert E_NOT_LINEAR in codes_for(guard("n * m > 0", locals_="n : Int, m : Int"))


def test_multiplication_by_a_literal_is_fine():
    assert check_source(guard("2 * n > 0", locals_="n : Int"))
    assert check_source(guard("n * 2 > 0", locals_="n : Int"))


def test_division_by_a_variable_is_rejected():
    assert E_NOT_LINEAR in codes_for(guard("n / m > 0", locals_="n : Int, m : Int"))


def test_division_by_zero_is_rejected():
    assert E_DIV_BY_ZERO in codes_for(guard("n / 0 > 0", locals_="n : Int"))


def test_register_to_register_comparison_is_rejected():
    assert E_REG_REG_COMPARE in codes_for(
        guard("a > b", decls="register a : Int register b : Int", ports="↓a, ↓b"))


def test_indirect_register_comparison_is_also_rejected():
    """`a > b + 1` compares two registers just as directly as `a > b`."""
    assert E_REG_REG_COMPARE in codes_for(
        guard("a > b + 1", decls="register a : Int register b : Int", ports="↓a, ↓b"))


def test_one_register_against_a_local_is_allowed():
    assert check_source(guard("a > n", decls="register a : Int", locals_="n : Int",
                              ports="↓a"))


# --- port signatures in the temporal formula -------------------------------------------------


def _policy_with_formula(formula: str) -> str:
    return ("policy P { id : String register r : Int "
            "event E[↓r]() well_formed true "
            "eventLabel C[↓r] matches E when true "
            f"formula {formula} }}")


def test_formula_must_repeat_the_declared_signature():
    assert E_PORT_SIGNATURE in codes_for(_policy_with_formula("C[]"))
    assert E_PORT_SIGNATURE in codes_for(_policy_with_formula("C[↑r]"))


def test_matching_signature_is_accepted():
    assert check_source(_policy_with_formula("G C[↓r]"))


def test_signature_comparison_ignores_order():
    source = ("policy P { id : String register a : Int register b : Int "
              "event E[↓a, ↓b]() well_formed true "
              "eventLabel C[↓a, ↓b] matches E when true "
              "formula C[↓b, ↓a] }")
    assert check_source(source)


def test_unknown_proposition_in_the_formula():
    assert E_UNKNOWN_PROPOSITION in codes_for(_policy_with_formula("Nope[]"))


def test_port_signature_equality_is_set_based():
    from src.core.diagnostics import Span
    from src.parser.ast import BIND, Port

    span = Span.unknown()
    one = PortSignature((Port(BIND, "a", span), Port(BIND, "b", span)))
    other = PortSignature((Port(BIND, "b", span), Port(BIND, "a", span)))
    assert one == other and hash(one) == hash(other)


# --- fragments -------------------------------------------------------------------------------


@pytest.mark.parametrize("formula,expected", [
    ("G(C[↓r] implies F C[↓r])", Fragment.FUTURE_ONLY),
    ("X C[↓r]", Fragment.FUTURE_ONLY),
    ("C[↓r] U C[↓r]", Fragment.FUTURE_ONLY),
    ("G(C[↓r] implies O C[↓r])", Fragment.PAST_IN_FUTURE),
    ("C[↓r] S C[↓r]", Fragment.PAST_IN_FUTURE),
    ("Y C[↓r]", Fragment.PAST_IN_FUTURE),
])
def test_supported_fragments(formula, expected):
    assert check_source(_policy_with_formula(formula)).fragment is expected


@pytest.mark.parametrize("formula", [
    "O(X C[↓r])",
    "G(O(C[↓r] U C[↓r]))",
    "C[↓r] S (F C[↓r])",
])
def test_future_inside_past_is_accepted_as_mixed(formula):
    """Rejected until M12; now compiled whole through first-order logic."""
    assert check_source(_policy_with_formula(formula)).fragment is Fragment.MIXED_NESTED


def test_the_offending_subformula_is_still_named_by_the_classifier():
    from src.parser.fragment import offending_subformula
    from src.parser.parse import parse_formula
    from src.parser.pretty import formula as show

    assert show(offending_subformula(parse_formula("G(A[] implies O(X B[]))"))) \
        == "(O (X B[]))"


# --- accumulation ----------------------------------------------------------------------------


def test_several_errors_are_reported_together():
    codes = codes_for("policy P { id : String register r : Nope register r : Int formula Nope[] }")
    assert E_UNKNOWN_SORT in codes and E_DUPLICATE_NAME in codes
    assert E_UNKNOWN_PROPOSITION in codes


def test_checked_policy_is_immutable(example_source):
    from dataclasses import FrozenInstanceError

    checked = check_source(example_source)
    with pytest.raises(FrozenInstanceError):
        checked.name = "other"


# --- the slice id -------------------------------------------------------------------------

_ID_BASE = """policy P {{
  id : String
  register r : String
  {decl}
  event E[↓r]() well_formed {wf}
  eventLabel E[↓r] matches E when {when}
  formula F E[↓r]
}}"""


def _id_policy(decl: str = "", wf: str = "true", when: str = "true"):
    from src.parser.typecheck import check as _check
    return _check(parse(_ID_BASE.format(decl=decl, wf=wf, when=when)))


def test_id_is_readable_without_a_port():
    policy = _id_policy(wf='id != ""', when='id in ["a", "b"]')
    (var,) = T.free_vars(policy.events[0].well_formed)
    assert (var.name, var.sort, var.kind) == ("id", T.STRING, T.SLICE)


def test_id_may_be_compared_with_a_register():
    """The spec excludes register-register comparisons; `id` is not a register."""
    _id_policy(wf="r == id")


def test_id_is_a_String():
    with pytest.raises(DiagnosticError) as exc:
        _id_policy(wf="id > 0")
    assert "E_NOT_NUMERIC" in exc.value.codes or "E_SORT_MISMATCH" in exc.value.codes


@pytest.mark.parametrize("decl", [
    "register id : String",
    "sort S = { id, other }",
])
def test_id_cannot_be_declared(decl):
    with pytest.raises(DiagnosticError) as exc:
        _id_policy(decl=decl)
    assert "E_RESERVED_NAME" in exc.value.codes


def test_id_cannot_name_a_local():
    from src.parser.typecheck import check as _check
    source = """policy P {
  id : String
  event E[](local id : Int) well_formed true
  eventLabel E[] matches E when true
  formula F E[]
}"""
    with pytest.raises(DiagnosticError) as exc:
        _check(parse(source))
    assert "E_RESERVED_NAME" in exc.value.codes
