"""F6: the `response` declaration — parse, print, check, and the artifact's policy view."""

from __future__ import annotations

import pytest
from src.artifact.codec import view_from, view_to
from src.core.diagnostics import DiagnosticError
from src.core.policy import PolicyView
from src.parser.parse import parse
from src.parser.pretty import policy as pretty
from src.parser.typecheck import check

BASE = """policy P {{ id : String
  event a[]() well_formed true
  event b[]() well_formed true
  event ok[]() well_formed true
  event no[]() well_formed true
  eventLabel A[] matches a when true
  eventLabel B[] matches b when true
  eventLabel Ok[] matches ok when true
  eventLabel No[] matches no when true
{responses}
  formula F Ok[]
}}"""


def _check(responses: str):
    return check(parse(BASE.format(responses=responses)))


def test_declared_responses_split_the_events():
    policy = _check("  response a -> ok | no\n  response b -> ok")
    assert policy.response_table == {"a": ("ok", "no"), "b": ("ok",)}
    assert policy.environment_events == {"ok", "no"}
    assert policy.answers("ok") == ("a", "b") and policy.answers("a") == ()


def test_the_declaration_prints_and_survives_the_artifact():
    source = BASE.format(responses="  response a -> ok | no")
    assert "response a -> ok | no" in pretty(parse(source))
    view = PolicyView.of(check(parse(source)))
    assert view_from(view_to(view)).responses == (("a", ("ok", "no")),)
    assert "responses" not in view_to(PolicyView.of(_check("")))


@pytest.mark.parametrize("bad", [
    "  response a -> nothing",               # unknown event
    "  response a -> ok\n  response a -> no",  # two lines for one call
    "  response a -> ok | ok",               # repeated
    "  response a -> a",                     # answers itself
    "  response a -> ok\n  response ok -> no",  # a result that is answered
])
def test_malformed_responses_are_errors(bad):
    with pytest.raises(DiagnosticError) as err:
        _check(bad)
    assert any(d.code == "E_RESPONSE" for d in err.value.diagnostics)
