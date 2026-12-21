"""M9b — objectives (plan §7): extendability *with a goal*, from the same engine.

An objective is an LTLf formula over the policy's labels, read on the suffix `v · End` that
starts at the query position. The question becomes

    is there a finite v such that  u · v · End |= Phi   and   v · End |= objective ?

and it is answered by the unchanged layered `CoReach` (`compute_coreach`) run on the
product `A_Phi x A_obj`: product states are `(q, m)`, a product state may terminate iff both
components accept after `{End}`, and a query from policy state `q` enters at `(q, m0)`.
Nothing in M6 or M8 knows an objective exists.

Built in:

    Trivial            true                            plain extendability (M8's table)
    Eventually(A)      F A                             A still happens, at some point
    WithinK(A, k)      A or X A or ... or X^(k-1) A    A happens among the next k events

`k` counts the *agent's* events (F6): when the policy declares `response c -> r1 | ...`,
the results `r_i` are the environment's and do not use up the window, which then runs up to
(not including) the `k+1`-th agent call, so the answer to the `k`-th call is still inside it.
Without `response` lines every event is the agent's and this is "among the next k events",
built from the same formula as before. The End letter never carries a label, so it cannot
discharge `A`. `WithinK(A, 0)` is `false`.

`A` may also be several labels, meaning *any* of them (`Eventually(("Big", "Transfer"))` is
`F(Big or Transfer)`), and an objective may be *about an action* (M9c.2): built by
`letters.action_objective`, it reads the labels that identify the action, and its `reference`
reads the action name itself, so the oracle checks that those labels really do identify it.

Objective formulas go through the same Spot path as policies (decision D1), including its
direct-semantics validation, so no automaton here is written by hand. Each objective also
carries `reference`, a few lines of plain Python that decide it on a label sequence. The
product never reads that: it is what the explicit oracle checks the product against.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, replace
from functools import lru_cache

from ..automata.compile import compile_formula
from ..automata.product import letter_product, objective_product
from ..automata.symbolic_dfa import END, SymbolicDFA
from ..core.diagnostics import Span
from ..core.policy import uses_lists
from ..parser import ast as A
from .coreach import compute_coreach
from .step_relation import StepRelation
from .table import CoReachTable

_SPAN = Span.unknown("<objective>")


class ObjectiveError(ValueError):
    """An objective that does not fit the policy, e.g. it names an undeclared label."""


class Reference:
    """Direct semantics of an objective over the labels of the events in `v`.

    `start()` is the progress before any event, `advance` reads one event's label set, and
    `done` says whether `v · End` satisfies the objective. Progress values must be hashable
    and finitely many, so a breadth-first search over `(configuration, progress)` terminates.
    """

    def start(self) -> Hashable: ...
    def advance(self, progress: Hashable, labels: frozenset[str]) -> Hashable: ...
    def done(self, progress: Hashable) -> bool: ...

    def advance_event(self, progress: Hashable, action: str,
                      labels: frozenset[str]) -> Hashable:
        """What the oracle calls: the action is available too, for objectives about one."""
        return self.advance(progress, labels)


@dataclass(frozen=True)
class Trivial:
    """No goal: M8's plain extendability. Kept as an objective so callers need no special case."""

    @property
    def id(self) -> str:
        return "Trivial"

    @property
    def labels(self) -> frozenset[str]:
        return frozenset()

    def formula(self) -> A.TFormula:
        return A.TTrue(_SPAN)

    @property
    def reference(self) -> Reference:
        return _TrivialReference()


class _Target:
    """What `A` is: one label or several (any of them), or an action identified by labels."""

    label: str | tuple[str, ...]
    action: str | None

    @property
    def targets(self) -> tuple[str, ...]:
        return (self.label,) if isinstance(self.label, str) else tuple(sorted(self.label))

    @property
    def name(self) -> str:
        """`@Transfer` for an action, `Big|Transfer` for several labels, `Big` for one."""
        return f"@{self.action}" if self.action is not None else "|".join(self.targets)

    @property
    def labels(self) -> frozenset[str]:
        return frozenset(self.targets)

    def _hit(self) -> A.TFormula:
        props = [_prop(name) for name in self.targets]
        out = props[0]
        for p in props[1:]:
            out = A.TBinary("or", out, p, _SPAN)
        return out

    def _matches(self) -> _Matcher:
        return _Matcher(self.targets, self.action)


@dataclass(frozen=True)
class Eventually(_Target):
    """`F A`: some event of the completion carries label `A` (or is action `A`)."""

    label: str | tuple[str, ...]
    action: str | None = None

    @property
    def id(self) -> str:
        return f"Eventually({self.name})"

    def formula(self) -> A.TFormula:
        return A.TUnary("F", self._hit(), _SPAN)

    @property
    def reference(self) -> Reference:
        return _EventuallyReference(self._matches())


@dataclass(frozen=True)
class WithinK(_Target):
    """`A` happens within the next `k` agent events.

    `results` are the labels that identify the environment's events (one result action is
    identified by its labels, or by its hidden `@r`), `result_actions` those actions' names
    for the reference. Both empty: every event counts, `A or X A or ... or X^(k-1) A`.
    They are filled in from the policy by `calls_only`, never by hand, and are not part of
    the id: one policy has one way of counting.
    """

    label: str | tuple[str, ...]
    k: int
    action: str | None = None
    results: tuple[str, ...] = ()
    result_actions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.k < 0:
            raise ObjectiveError(f"WithinK needs k >= 0, got {self.k}")

    @property
    def id(self) -> str:
        return f"WithinK({self.name},{self.k})"

    @property
    def labels(self) -> frozenset[str]:
        return frozenset(self.targets) | frozenset(self.results)

    def formula(self) -> A.TFormula:
        if self.k == 0:
            return A.TFalse(_SPAN)
        if self.results:
            return self._calls_formula()
        disjuncts = []
        for i in range(self.k):
            f: A.TFormula = self._hit()
            for _ in range(i):
                f = A.TUnary("X", f, _SPAN)
            disjuncts.append(f)
        out = disjuncts[0]
        for f in disjuncts[1:]:
            out = A.TBinary("or", out, f, _SPAN)
        return out

    def _calls_formula(self) -> A.TFormula:
        """`W_k`, with `R` = "a result event" and `H` = "an `A` event":

            W_0 = R U (R and H)                          before the next agent call
            W_j = R U (H or (not R and X W_{j-1}))       before the (j+1)-th one
        """
        hit = self._hit()
        result = _any(self.results)
        window = A.TBinary("U", result, A.TBinary("and", result, hit, _SPAN), _SPAN)
        for _ in range(self.k):
            call_then = A.TBinary("and", A.TUnary("not", result, _SPAN),
                                  A.TUnary("X", window, _SPAN), _SPAN)
            window = A.TBinary("U", result, A.TBinary("or", hit, call_then, _SPAN), _SPAN)
        return window

    @property
    def reference(self) -> Reference:
        return _WithinKReference(self._matches(), self.k, self.results, self.result_actions)


Objective = Trivial | Eventually | WithinK


def _prop(name: str) -> A.TProp:
    return A.TProp(name, (), _SPAN)


def _any(names) -> A.TFormula:
    props = [_prop(name) for name in names]
    out = props[0]
    for p in props[1:]:
        out = A.TBinary("or", out, p, _SPAN)
    return out


def calls_only(policy, objective: Objective) -> tuple[object, Objective]:
    """(policy, objective) with `WithinK` counting the agent's events only (F6).

    A no-op without `response` lines, and for other objectives. Otherwise the policy gains
    the hidden labels that identify its results (`with_hidden_labels`; the formula, and with
    it the automaton and the plain table, are unchanged) and the objective reads them.
    """
    if (not isinstance(objective, WithinK) or objective.results
            or not getattr(policy, "environment_events", None)):
        return policy, objective
    from .channel import with_hidden_labels_for
    from .letters import action_target
    policy = with_hidden_labels_for(policy)
    actions = tuple(sorted(policy.environment_events))
    labels = tuple(sorted({name for r in actions for name in action_target(policy, r)}))
    return policy, replace(objective, results=labels, result_actions=actions)


# --- direct semantics (the oracle's side) ----------------------------------------------


class _TrivialReference(Reference):
    def start(self):
        return None

    def advance(self, progress, labels):
        return None

    def done(self, progress):
        return True


@dataclass(frozen=True)
class _Matcher:
    """Does one event count as `A`? By its labels — or, for an action, by its action name,
    which is exactly what the label-based product has to agree with."""

    targets: tuple[str, ...]
    action: str | None

    def __call__(self, action: str | None, labels: frozenset[str]) -> bool:
        if self.action is not None and action is not None:
            return action == self.action
        return any(name in labels for name in self.targets)


@dataclass(frozen=True)
class _EventuallyReference(Reference):
    hit: _Matcher

    def start(self):
        return False

    def advance(self, progress, labels):
        return self.advance_event(progress, None, labels)

    def advance_event(self, progress, action, labels):
        return progress or self.hit(action, labels)

    def done(self, progress):
        return progress


@dataclass(frozen=True)
class _WithinKReference(Reference):
    hit: _Matcher
    k: int
    results: tuple[str, ...] = ()
    result_actions: tuple[str, ...] = ()

    def start(self):
        return (0, False)                 # (agent events read, k+1 = window closed; A seen)

    def advance(self, progress, labels):
        return self.advance_event(progress, None, labels)

    def _is_result(self, action, labels) -> bool:
        if action is not None and self.result_actions:
            return action in self.result_actions
        return any(name in labels for name in self.results)

    def advance_event(self, progress, action, labels):
        calls, seen = progress
        if seen or calls > self.k or self.k == 0:
            return progress
        if not self._is_result(action, labels):
            calls += 1
            if calls > self.k:
                return (calls, False)
        return (calls, self.hit(action, labels))

    def done(self, progress):
        return progress[1]


# --- the product path ----------------------------------------------------------------


def objective_automaton(objective: Objective, propositions: frozenset[str],
                        letters: tuple[frozenset[str], ...] | None = None) -> SymbolicDFA:
    """The objective's DFA, validated against the direct semantics.

    Compiled over the objective's own labels only: a guard that does not mention a label
    leaves it free, so the product with the policy DFA needs nothing more — and validating
    over one label instead of the policy's whole alphabet is what keeps this cheap.
    `letters`, when given, are the feasible letters over those labels (M13): an action
    objective over six mutually exclusive labels then validates on 7 letters, not 64.
    """
    missing = objective.labels - propositions
    if missing and getattr(objective, "action", None) is not None:
        raise ObjectiveError(
            f"{objective.id} reads {', '.join(sorted(missing))}; build it with "
            f"`letters.action_objective` against `letters.with_hidden_labels(policy)`")
    if missing:
        names = ", ".join(sorted(missing))
        raise ObjectiveError(
            f"{objective.id} names {names}, which the policy does not declare as a label; "
            f"objectives read labels, so add `eventLabel {sorted(missing)[0]}[...] matches "
            f"<Action> when true` to talk about an action")
    if letters is not None:
        letters = tuple(sorted({frozenset(s) for s in letters}, key=sorted))
    return _compiled(objective, letters)


@lru_cache(maxsize=256)
def _compiled(objective: Objective, letters: tuple[frozenset[str], ...] | None) -> SymbolicDFA:
    """Objectives are frozen values; their automata depend on nothing else but the letters."""
    # Validate on every word long enough to put `A` just past the window: for WithinK that
    # is k + 1 letters, the length that tells k apart from k + 1.
    k = getattr(objective, "k", 0)
    length = max(3, k + 1)
    if getattr(objective, "results", ()):     # calls and answers interleave: 2(k+1), capped
        length = max(3, min(2 * (k + 1), 7))
    return compile_formula(objective.formula(), objective.labels, letters=letters,
                           validate_length=length).dfa


def objective_relation(policy, dfa: SymbolicDFA, objective: Objective
                       ) -> tuple[StepRelation, dict[int, int] | None]:
    """The step relation `CoReach` runs on, and the entry map (None for `Trivial`)."""
    relation, entry, _, _ = _objective_parts(policy, dfa, objective)
    return relation, entry


def _objective_parts(policy, dfa: SymbolicDFA, objective: Objective):
    """(relation, entry map, product state -> (q, m) or None, objective automaton or None)."""
    from .channel import relation_for  # M14: the list channel, when it applies
    policy, objective = calls_only(policy, objective)
    if isinstance(objective, Trivial):
        return relation_for(policy, dfa), None, None, None
    if dfa.alphabet is None:
        product, entry = objective_product(
            dfa, objective_automaton(objective, policy.propositions))
        return relation_for(policy, product), entry, None, None
    # M13.6: both automata over feasible letters; the product by lookup.
    from .letters import feasible_letters
    enumerated = policy
    if uses_lists(policy):
        from .list_letters import letters_view
        enumerated = letters_view(policy)
    goal = objective_automaton(objective, policy.propositions,
                               feasible_letters(enumerated, objective.labels))
    read = (dfa.propositions | goal.propositions) - {END}
    letters = (*feasible_letters(enumerated, read), frozenset({END}))
    product, entry, pairs = letter_product(dfa, goal, letters)
    return relation_for(policy, product), entry, pairs, goal


def settled_objective_states(goal: SymbolicDFA) -> tuple[frozenset[int], frozenset[int]]:
    """(met, impossible) states of an objective automaton over its alphabet: from a `met`
    state every word is accepted, from an `impossible` one none is."""
    letters = goal.alphabet or ()
    successors = {m: {goal.step(m, s) for s in letters} - {None} for m in goal.states}

    def reach(m: int) -> set[int]:
        seen, frontier = {m}, [m]
        while frontier:
            for n in successors[frontier.pop()]:
                if n not in seen:
                    seen.add(n)
                    frontier.append(n)
        return seen

    met, impossible = set(), set()
    for m in goal.states:
        reachable = reach(m)
        if reachable <= goal.accepting:
            met.add(m)
        elif not reachable & goal.accepting:
            impossible.add(m)
    return frozenset(met), frozenset(impossible)



def compute_objective(policy, dfa: SymbolicDFA, objective: Objective, *,
                      optimize: bool = True, plain: CoReachTable | None = None,
                      letter_qe=None, semantics: str | None = None) -> CoReachTable:
    """`CoReach` for `(policy, objective)`: one table, queried from any policy state.

    Over an automaton with an alphabet (M13.6), product states whose outcome is settled are
    pinned rather than recomputed. Once the objective is met, what remains is the plain
    question, so such a state `(q, m)` has the entry of `q` in `plain` (the plain table of
    the same `policy` and `dfa`, when given); once it can no longer be met, `false`.

    `letter_qe` (`symbolic.LetterQE` for `policy`) shares eliminated edge parts across the
    tables built with it; every table of one policy can use one.

    `semantics` (F6) is "coop" or "game"; None takes `plain`'s, so every table built from a
    game plain table — the explanation tables included — is a game table too. A game
    objective table pins its met states to the plain *game* table.
    """
    if semantics is None:
        semantics = plain.semantics if plain is not None else "coop"
    if plain is not None and plain.semantics != semantics:
        raise ValueError(f"a {semantics} objective table needs a {semantics} plain table, "
                         f"not a {plain.semantics} one")
    relation, entry, pairs, goal = _objective_parts(policy, dfa, objective)
    pinned: dict = {}
    if pairs is not None:
        import z3

        met, impossible = settled_objective_states(goal)
        for state, (q, m) in pairs.items():
            if m in impossible:
                pinned[state] = {mask: z3.BoolVal(False) for mask in relation.masks}
            elif m in met and plain is not None:
                pinned[state] = {mask: plain.entries[(q, mask)] for mask in relation.masks}
    if semantics == "game":
        from .channel import game_table
        # with its environment tables: a strategy (`explain.strategy`) reads `E[c]` of
        # `WithinK(@a, j)` after each call
        table = game_table(relation, with_environment=True, optimize=optimize,
                           pinned=pinned)
        for env in (table.environment or {}).values():
            env.entry = entry
    else:
        table = compute_coreach(relation, optimize=optimize, pinned=pinned,
                                letter_qe=letter_qe)
    table.entry = entry
    table.objective = objective.id
    return table
