"""F6 end to end: `semantics="game"` through the artifact, its document, and the guard.

The policy: booking may fail, and after a failure nothing can complete the task. `done` is
a safe way to finish. Cooperatively `book` is fine (the tool may say `booked`); in the game
the environment answers `failed`, so `book` is refused while `done` is available, and
accepted by the cooperative fallback when no safe move exists.
"""

from __future__ import annotations

import json

import pytest
from src import api
from src.artifact.bundle import from_document, to_document
from src.core.events import RawEvent

BOOKING = """policy Booking { id : String
  event book[]()    well_formed true
  event booked[]()  well_formed true
  event failed[]()  well_formed true
  event done[]()    well_formed true
  eventLabel Book[]   matches book when true
  eventLabel Booked[] matches booked when true
  eventLabel Failed[] matches failed when true
  eventLabel Done[]   matches done when true
  response book -> booked | failed
  formula F(Done[] or Booked[]) and G(Failed[] implies G not (Done[] or Booked[]))
}"""

# The same task without the safe move: no strategy wins against every answer.
NO_SAFE_MOVE = BOOKING.replace("  event done[]()    well_formed true\n", "") \
    .replace("  eventLabel Done[]   matches done when true\n", "") \
    .replace("Done[] or Booked[]", "Booked[]")


def _event(action):
    return RawEvent("s", action, {}, {})


@pytest.fixture(scope="module")
def game():
    return api.compile_policy(BOOKING, semantics="game", k_max=2)


def test_a_cooperative_artifact_is_unchanged():
    artifact = api.compile_policy(BOOKING, explain=False)
    document = to_document(artifact)
    assert artifact.game is None and artifact.semantics == "coop"
    assert "game" not in document and "semantics" not in document["key"]
    assert "semantics" not in document["table"]


def test_every_table_of_a_game_artifact_is_a_game_table(game):
    assert game.semantics == "game"
    assert game.table.semantics == "coop"               # the fallback
    assert game.game.semantics == "game"
    assert set(game.game.environment) == {"book"}
    assert all(game.explanations.tables[name].semantics == "game"
               for name in game.explanations.tables)


def test_the_game_artifact_survives_its_document(game):
    loaded = from_document(json.loads(json.dumps(to_document(game))), source=BOOKING)
    assert loaded.semantics == "game"
    assert set(loaded.game.environment) == {"book"}
    q = loaded.dfa.initial
    for table in (loaded.game, game.game):
        assert table.query(q, {}, "s") == "SAT"
    after_book = game.dfa.step(q, frozenset({"Book"}))
    assert loaded.game.environment["book"].query(after_book, {}, "s") == "UNSAT"


def test_strict_refuses_a_call_the_environment_can_defeat(game):
    coop = api.open_monitor(api.compile_policy(BOOKING, explain=False))
    assert api.check(coop, _event("book"), commit=False).accepted
    monitor = api.open_monitor(game)
    refused = api.check(monitor, _event("book"), commit=False)
    assert not refused.accepted
    assert "some answer to it" in str(refused.diagnostics[0].message)
    assert api.check(monitor, _event("done"), commit=False).accepted


def test_without_a_safe_move_the_guard_falls_back_to_cooperation():
    artifact = api.compile_policy(NO_SAFE_MOVE, semantics="game", explain=False)
    monitor = api.open_monitor(artifact)
    assert artifact.game.query(artifact.dfa.initial, {}, "s") == "UNSAT"
    assert api.check(monitor, _event("book")).accepted
    assert monitor.extendability.reason == "fallback"
    # the result has already happened: checked cooperatively, never refused for the game
    assert api.check(monitor, _event("booked")).accepted
    assert monitor.extendability.reason == "result"
