"""F6: strategy trees, played against every answer the environment can give.

`StrategyBuilder.build` turns a "yes" of the `WithinK(@a, k)` game table into a tree. A tree
is checked by *playing* it on concrete events, with no reference to how it was built:

* at an agent node, the first choice whose formula is satisfiable with the values so far
  must yield a concrete call that `concrete_step` accepts and that lands where the move says;
* after a call with a response, *every* concrete answer the explicit oracle can produce
  (`GameOracle.events`, all values of the finite sorts) must match one of the node's answer
  branches, and play continues there;
* a leaf calls `a` itself, and the oracle must agree that the agent still wins after it;
* no play uses more than k agent calls.

So "within k, whatever the environment does" is verified by enumeration against the oracle,
on generated policies, for every agent action and k ≤ 3.
"""

from __future__ import annotations

import random

from pathlib import Path

import pytest
import z3
from src.automata.compile import compile_policy
from src.core import theory_ast as T
from src.core.events import RawEvent
from src.explain.search import Budget, Stepper
from src.explain.strategy import StrategyBuilder, render
from src.offlineProcessor.baseline import configurations
from src.offlineProcessor.channel import (
    action_letters_for,
    game_table,
    relation_for,
    with_hidden_labels_for,
)
from src.offlineProcessor.game_baseline import GameOracle
from src.offlineProcessor.letters import action_objective
from src.offlineProcessor.objective import compute_objective
from src.onlineProcessor.concrete_step import concrete_step
from src.onlineProcessor.slice_state import SliceState
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check
from tests.policy_generator import SLICE_IDS
from tests.test_game_within_k import BOOKING

TRIP = """policy Trip { id : String
  register dist : Int
  event check[]()           well_formed true
  event measured[↓dist]()   well_formed dist >= 0
  event waive[]()           well_formed true
  event approved[]()        well_formed true
  event denied[]()          well_formed true
  event escalate[]()        well_formed true
  event book[]()            well_formed true
  eventLabel Measured[↓dist] matches measured when true
  eventLabel Far[↓dist]      matches measured when dist > 500
  eventLabel Approved[]      matches approved when true
  eventLabel Escalated[]     matches escalate when true
  eventLabel Book[]          matches book when true
  response check -> measured
  response waive -> approved | denied
  formula G(Book[] implies O Measured[↓dist])
      and G((Book[] and O Far[↓dist]) implies O (Approved[] or Escalated[]))
}"""


def setup(source):
    policy = check(parse_policy(source))
    dfa = compile_policy(policy).dfa
    prepared = with_hidden_labels_for(policy)
    plain = game_table(relation_for(prepared, dfa))
    cache = {}

    def objective(action, k):
        if (action, k) not in cache:
            cache[action, k] = compute_objective(
                prepared, dfa, action_objective(prepared, action, k), plain=plain)
        return cache[action, k]

    builder = StrategyBuilder(Stepper(prepared, dfa, action_letters_for(prepared)), plain,
                              objective)
    builder.check_invariant = True
    return prepared, dfa, builder


# --- playing a tree --------------------------------------------------------------------


def _equalities(builder, move, tag, event):
    ctx = builder.stepper.steps.ctx
    out = []

    def eq(var, value):
        out.append(ctx.formula(T.Cmp("==", var, T.Const(value, var.sort))))

    for var in move.step.locals:
        eq(T.Var(f"{var.name}#{tag}", var.sort, var.kind), event.locals[var.name.split("@", 2)[2]])
    for register in sorted(move.after - move.before):
        eq(builder.stepper.relation.y(register), event.payload[register])
    return out


def play(builder, oracle, strategy, root: SliceState) -> int:
    """Plays every branch; returns the number of complete plays. Fails on any deviation."""
    stepper = builder.stepper
    action = strategy.action
    plays = 0

    def agent(node, state, assign, calls):
        nonlocal plays
        assert not node.truncated and not node.uncovered and not node.incomplete
        for choice in node.choices:
            status, model = stepper.solve([*assign, choice.formula], root, Budget())
            if status != "SAT":
                continue
            event = builder._event(choice.move, choice.tag, model, root)
            stepped = concrete_step(state, event, stepper.full)
            assert stepped.accepted and stepped.state.q == choice.move.target, (str(state), event)
            after = stepped.state
            assert calls + 1 <= strategy.k
            assign2 = [*assign, *_equalities(builder, choice.move, choice.tag, event)]
            if choice.target:
                wins = (oracle.environment_loses(action, after) if action in oracle.responses
                        else oracle.agent_wins(after))
                assert wins, (str(state), event)
                plays += 1
                return
            if choice.answers is None:
                agent(choice.next, after, assign2, calls + 1)
                return
            results = set(oracle.responses[event.action])
            answered = 0
            for answer in oracle.events(after):
                if answer.action not in results:
                    continue
                landed = concrete_step(after, answer, stepper.full)
                if not landed.accepted:
                    continue
                answered += 1
                for branch in choice.answers:
                    if (branch.move.action != answer.action
                            or branch.move.target != landed.state.q
                            or branch.move.after != frozenset(landed.state.bound)):
                        continue
                    eqs = _equalities(builder, branch.move, branch.tag, answer)
                    if stepper.solve([*assign2, *eqs, branch.formula], root, Budget())[0] == "SAT":
                        agent(branch.next, landed.state, [*assign2, *eqs], calls + 1)
                        break
                else:
                    raise AssertionError(f"answer {answer} after {event} has no branch")
            assert answered, "a call nothing answers is losing; the tree took one"
            return
        raise AssertionError(f"no choice applies at {state}")

    agent(strategy.root, root, [], 0)
    return plays


# --- examples --------------------------------------------------------------------------


def test_trip_needs_three_calls_and_branches_on_the_distance():
    prepared, dfa, builder = setup(TRIP)
    start = SliceState(dfa.initial, slice_id="s")
    assert builder.build(start, "book", 1) is None
    assert builder.build(start, "book", 2) is None     # a far trip needs a third call
    strategy = builder.build(start, "book", 3)
    assert strategy is not None and strategy.complete
    (first,) = strategy.root.choices
    assert first.move.action == "check" and not first.target
    assert {a.move.action for a in first.answers} == {"measured"}
    assert len(first.answers) == 2                      # near and far: different plans
    plans = sorted(tuple(c.move.action for c in _line(a.next)) for a in first.answers)
    assert plans == [("book",), ("escalate", "book")]
    text = render(strategy)
    assert "check()" in text and "escalate()" in text and "✓" in text


def _line(node):
    out = []
    while node is not None:
        (choice,) = node.choices
        out.append(choice)
        node = choice.next
    return out


def test_first_move_only():
    _, dfa, builder = setup(TRIP)
    strategy = builder.build(SliceState(dfa.initial, slice_id="s"), "book", 3, max_depth=1)
    (first,) = strategy.root.choices
    assert first.move.action == "check"
    assert all(a.next.truncated for a in first.answers)
    assert not strategy.complete and strategy.sound
    assert "still guaranteed within" in render(strategy)


def test_booking_refusal_names_the_spoiling_answer():
    """`book` is refused in game mode because `failed` may answer it."""
    _, dfa, builder = setup(BOOKING)
    from src.core.events import RawEvent
    start = SliceState(dfa.initial, slice_id="s")
    spoiler = builder.spoiler(start, RawEvent("s", "book", {}, {}))
    assert spoiler is not None and spoiler.action == "failed"
    assert builder.spoiler(start, RawEvent("s", "done", {}, {})) is None   # no response
    assert builder.build(start, "book", 1) is None     # refused now
    strategy = builder.build(start, "book", 2)         # after done, a failure is harmless
    assert [c.move.action for c in _line(strategy.root)] == ["done", "book"]


def test_a_result_is_not_a_target():
    _, dfa, builder = setup(BOOKING)
    with pytest.raises(ValueError, match="environment"):
        builder.build(SliceState(dfa.initial, slice_id="s"), "booked", 1)


# --- generated policies: every tree, every answer ---------------------------------------


POOL = [
    "G(Go[] implies O Got[↓c])",
    "G(Go[] implies O (Got[↓c] or Nothing[]))",
    "G((Go[] and O Bad[↓c]) implies O Fixed[↓b])",
    "G(Fixed[↓b] implies O Got[↓c])",
    "G(Nothing[] implies G not Go[])",
    "G((Go[] and O Nothing[]) implies O Fixed[↓b])",
    "F Go[]",
]


def game_policy(seed: int) -> str:
    rnd = random.Random(seed)
    bad = rnd.choice(["c == R", "c != B", "c == G and f", "f"])
    got_wf = rnd.choice(["true", "c != B", "id == \"s\" or c == R"])
    fix_wf = rnd.choice(["true", "b", "not b"])
    fixed = rnd.choice(["b", "true", "not b"])
    first = rnd.choice(POOL[:2])         # go always needs an answer before it
    formula = " and ".join([first, *rnd.sample(POOL[2:], rnd.randint(0, 2))])
    return f"""policy Game{seed} {{ id : String
  sort Color = {{ R, G, B }}
  register c : Color
  register b : Bool
  event ask[]()                    well_formed true
  event got[↓c](local f : Bool)    well_formed {got_wf}
  event none[]()                   well_formed true
  event fix[↓b]()                  well_formed {fix_wf}
  event go[]()                     well_formed true
  eventLabel Got[↓c]   matches got  when true
  eventLabel Bad[↓c]   matches got  when {bad}
  eventLabel Nothing[] matches none when true
  eventLabel Fixed[↓b] matches fix  when {fixed}
  eventLabel Go[]      matches go   when true
  response ask -> got | none
  formula {formula}
}}"""


BUILT: dict[int, tuple[int, int]] = {}


@pytest.mark.parametrize("seed", range(24))
def test_every_tree_wins_against_every_answer(seed):
    prepared, dfa, builder = setup(game_policy(seed))
    oracle = GameOracle(prepared, dfa)
    assert oracle.exact
    states = list(configurations(oracle, SLICE_IDS))[:4]
    built = branching = 0
    for state in states:
        for action in oracle.agent_events:
            for k in (1, 2, 3):
                strategy = builder.build(state, action, k)
                if strategy is None:
                    continue
                built += 1
                assert strategy.complete, (seed, action, k, str(state))
                assert play(builder, oracle, strategy, state) >= 1
                branching += any(len(c.answers or ()) > 1
                                 for n in strategy.walk() for c in n.choices)
    BUILT[seed] = (built, branching)


def test_the_generated_trees_are_not_trivial():
    """Runs after the seeds above: enough trees were built, and some branch on answers."""
    if len(BUILT) < 24:
        pytest.skip("run with the generated-policy tests")
    assert sum(b for b, _ in BUILT.values()) >= 200
    assert sum(r for _, r in BUILT.values()) >= 3


# --- bindings --------------------------------------------------------------------------

#: `saw` appends to a set: once `seen` holds a value, an answer either adds a new one or
#: names one already held. The two are separate moves (different masks) whose label
#: conditions read the same; `render(bindings=True)` tells them apart.
SEEN = """policy Seen { id : String
  sort Color = { Red, Blue }
  set seen : Color[2]
  event look[]()      well_formed true
  event saw[+seen]()  well_formed true
  event rest[]()      well_formed true
  event go[]()        well_formed true
  eventLabel Saw[+seen] matches saw when true
  eventLabel Go[]       matches go when true
  response look -> saw
  formula G(Go[] implies Y Saw[+seen])
}"""

SEEN_HISTORY = (RawEvent("s", "look", {}, {}), RawEvent("s", "saw", {"seen": "Red"}, {}),
                RawEvent("s", "rest", {}, {}))


def test_bindings_tell_apart_answers_that_differ_only_in_their_mask():
    from src.explain.strategy import to_data
    _, dfa, builder = setup(SEEN)
    state = SliceState(dfa.initial, slice_id="s")
    for event in SEEN_HISTORY:
        stepped = concrete_step(state, event, builder.stepper.full)
        assert stepped.accepted
        state = stepped.state
    strategy = builder.build(state, "go", 2)
    assert strategy is not None and strategy.complete
    (first,) = strategy.root.choices
    assert first.move.action == "look"
    assert sorted(a.binds for a in first.answers) == ["adds a new value to seen",
                                                      "value already in seen"]
    plain = render(strategy)
    assert "[" not in plain and plain.count("returns saw:") == 2
    shown = render(strategy, bindings=True)
    assert "returns saw [adds a new value to seen]:" in shown
    assert "returns saw [value already in seen]:" in shown
    data = to_data(strategy, lambda e: None)
    assert "binds" not in data["plan"]["choices"][0]
    data = to_data(strategy, lambda e: None, bindings=True)
    binds = sorted(a["binds"] for a in data["plan"]["choices"][0]["answers"])
    assert binds == ["adds a new value to seen", "value already in seen"]


def test_binding_text_of_a_plain_register():
    from src.explain.strategy import binding_text
    prepared, dfa, builder = setup(TRIP)
    (move,) = [m for m in builder.stepper.moves(dfa.initial, frozenset())
               if m.action == "measured"][:1]
    assert binding_text(prepared, move) == "sets dist"
    (check,) = [m for m in builder.stepper.moves(dfa.initial, frozenset())
                if m.action == "check"]
    assert binding_text(prepared, check) is None
