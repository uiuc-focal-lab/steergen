"""F6: `WithinK` counts the agent's events only, and the game objective tables are exact.

With `response c -> r1 | ...` the results are the environment's: they do not use up the
window, which runs up to (not including) the `k+1`-th agent call. Without `response` lines
nothing changes — the objective is the very same value as before.

The game objective tables (`compute_objective(..., semantics="game")`) are checked against
the explicit game oracle carrying the objective's reference progress: "can the agent force
`A` within k of its own moves, whatever the environment answers".
"""

from __future__ import annotations

import pytest
from src.automata.compile import compile_policy
from src.offlineProcessor.baseline import configurations
from src.offlineProcessor.channel import with_hidden_labels_for
from src.offlineProcessor.game_baseline import GameOracle
from src.offlineProcessor.letters import action_objective
from src.offlineProcessor.objective import WithinK, calls_only, compute_objective
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check
from tests.policy_generator import SLICE_IDS, generate
from tests.test_game_differential import with_response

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


def _policy(source):
    policy = check(parse_policy(source))
    return policy, compile_policy(policy).dfa


# --- counting ----------------------------------------------------------------------------


def test_results_do_not_use_up_the_window():
    policy, _ = _policy(BOOKING)
    _, objective = calls_only(policy, WithinK("Booked", 1))
    assert objective.results == ("Booked", "Failed")
    assert objective.id == "WithinK(Booked,1)"          # the id does not change
    ref = objective.reference

    def run(events):
        p = ref.start()
        for action, labels in events:
            p = ref.advance_event(p, action, frozenset(labels))
        return ref.done(p)

    book, booked, failed, done = (("book", {"Book"}), ("booked", {"Booked"}),
                                  ("failed", {"Failed"}), ("done", {"Done"}))
    assert run([book, booked])                       # the answer to call 1 is in the window
    assert not run([book, failed, book, booked])     # call 2 is outside it for k = 1
    assert run([booked])                             # a pending answer counts too
    _, two = calls_only(policy, WithinK("Booked", 2))
    assert two.reference.done(_advance(two.reference, [book, failed, book, booked]))
    assert not run([done, book, booked])


def _advance(ref, events):
    p = ref.start()
    for action, labels in events:
        p = ref.advance_event(p, action, frozenset(labels))
    return p


def test_without_responses_nothing_changes():
    policy, _ = _policy(BOOKING.replace("  response book -> booked | failed\n", ""))
    objective = WithinK("Booked", 3)
    assert calls_only(policy, objective) == (policy, objective)


# --- booking: cooperative yes, game no ----------------------------------------------------


@pytest.mark.parametrize("semantics, booked, done", [
    ("coop", "SAT", "SAT"),     # book, then (the environment kindly answers) booked
    ("game", "UNSAT", "SAT"),   # failed can always answer book; done is the agent's own
])
def test_booking_within_one_call(semantics, booked, done):
    policy, dfa = _policy(BOOKING)
    prepared = with_hidden_labels_for(policy)
    q = dfa.initial
    table = compute_objective(prepared, dfa, WithinK("Booked", 1), semantics=semantics)
    assert table.query(q, {}, "s") == booked
    table = compute_objective(prepared, dfa, action_objective(prepared, "done", 1),
                              semantics=semantics)
    assert table.query(q, {}, "s") == done


# --- generated policies against the game oracle ------------------------------------------


@pytest.mark.parametrize("seed", range(0, 40, 2))
def test_game_objective_tables_agree_with_the_oracle(seed):
    policy, dfa = _policy(with_response(generate(seed)))
    prepared = with_hidden_labels_for(policy)
    states = None
    for action in sorted(prepared.event_table):
        for k in (1, 2, 3):
            objective = action_objective(prepared, action, k)
            table = compute_objective(prepared, dfa, objective, semantics="game")
            assert table.semantics == "game"
            _, counted = calls_only(prepared, objective)
            oracle = GameOracle(prepared, dfa, objective=counted)
            assert oracle.exact
            if states is None:
                states = list(configurations(oracle, SLICE_IDS))
            for state in states:
                expected = oracle.agent_wins(state)
                got = table.query(state.q, state.store.values, state.slice_id)
                assert got == ("SAT" if expected else "UNSAT"), \
                    (seed, action, k, str(state))


GATE = """policy Gate { id : String
  event ask[]()  well_formed true
  event ok[]()   well_formed true
  event go[]()   well_formed true
  eventLabel Ok[] matches ok when true
  eventLabel Go[] matches go when true
  response ask -> ok
  formula (not Go[]) U Ok[]
}"""


@pytest.mark.parametrize("semantics, k, expected", [
    ("game", 1, "UNSAT"), ("game", 2, "SAT"), ("game", 3, "SAT"),
    ("coop", 1, "SAT"),       # cooperatively `ok` may simply arrive: go after 1 call
])
def test_the_answer_is_free(semantics, k, expected):
    """In the game `go` needs `ask, ok` first: 3 events but 2 agent calls, so k = 2
    suffices (counting every event would need 3)."""
    policy, dfa = _policy(GATE)
    prepared = with_hidden_labels_for(policy)
    table = compute_objective(prepared, dfa, action_objective(prepared, "go", k),
                              semantics=semantics)
    assert table.query(dfa.initial, {}, "s") == expected
