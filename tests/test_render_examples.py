"""High-level: the shipped example policies compile and print.

These run the whole stack — parser, type checker, both temporal backends, the product —
and are what keeps the worked output in docs/guide.md honest.
"""

from pathlib import Path

import pytest
from src.automata.backend import missing_backends
from src.automata.compile import compile_policy
from src.automata.render import _main, format_automaton, to_dot
from src.parser.parse import parse
from src.parser.typecheck import check

EXAMPLES = Path(__file__).parents[1] / "examples"
backends_only = pytest.mark.skipif(
    bool(missing_backends()), reason="a temporal backend is unavailable")


def compiled(name: str):
    source = (EXAMPLES / name).read_text()
    checked = check(parse(source, name))
    return checked, compile_policy(checked)


@backends_only
def test_confirm_high_transfer_prints():
    checked, automaton = compiled("confirm_high_transfer.policy")
    text = format_automaton(automaton.dfa, title=checked.name,
                            fragment=automaton.fragment.value)
    assert "ConfirmHighTransfer" in text
    assert "FUTURE_ONLY" in text
    assert "HighValueTransfer" in text and "Confirmed" in text
    assert "[initial" in text and "accepting" in text and "terminal" in text


@backends_only
def test_the_pending_obligation_state_is_the_only_non_terminal_one():
    """A high-value transfer awaiting confirmation is exactly where the run cannot end."""
    _, automaton = compiled("confirm_high_transfer.policy")
    non_terminal = automaton.dfa.states - automaton.terminal
    assert len(non_terminal) == 1
    pending = automaton.dfa.run([{"Transfer", "HighValueTransfer"}])
    assert non_terminal == {pending}


@backends_only
def test_approve_before_pay_is_a_past_policy_and_prints_product_labels():
    checked, _ = compiled("approve_before_pay.policy")
    automaton = compile_policy(checked, route="legacy")     # the product labels its states
    assert automaton.fragment.value == "PAST_IN_FUTURE"
    assert automaton.past_parts
    text = format_automaton(automaton.dfa, title=checked.name)
    assert "x" in text          # product state labels, e.g. (1x2)


@backends_only
def test_approve_before_pay_enforces_the_order():
    _, automaton = compiled("approve_before_pay.policy")
    dfa = automaton.dfa
    assert dfa.accepts([{"Approve"}, {"Pay"}, {"End"}]) is True
    assert dfa.accepts([{"Pay"}, {"Approve"}, {"End"}]) is False


@backends_only
@pytest.mark.parametrize("name", ["confirm_high_transfer.policy", "approve_before_pay.policy"])
def test_the_command_line_renders_both_examples(name, capsys):
    assert _main([str(EXAMPLES / name)]) == 0
    assert "alphabet" in capsys.readouterr().out


@backends_only
def test_the_command_line_emits_dot(capsys):
    assert _main([str(EXAMPLES / "confirm_high_transfer.policy"), "--dot"]) == 0
    assert capsys.readouterr().out.startswith("digraph automaton {")


@backends_only
def test_dot_output_names_every_state():
    _, automaton = compiled("confirm_high_transfer.policy")
    dot = to_dot(automaton.dfa)
    for state in automaton.dfa.states:
        assert f"  {state} [shape" in dot
