"""M9c.1–M9c.2 — which letters each action can produce, and objectives about actions.

A model emits an *action*; the automaton reads a *letter*, the set of labels the event
carries. Label names are unique and each matches one action, so an `A` event carries only
`A`'s labels, and which of them is decided by the event's values:

    cond[A, s] = well_formed_A  and  AND_{l in s} cond_l  and  AND_{l in L - s} not cond_l
    s in letters(A, L)   iff   cond[A, s] is satisfiable      (registers, ports, locals free)

where `L = labels(A) ∩ R` for the labels `R` a question reads. A label outside `R` gets
neither `cond` nor `not cond` — it is left free (∃) — so letters that differ only outside
`R` are one entry, and nothing is ever looked up by comparing a full letter (M9c.0, I1/I2).
The edge a letter takes from `q` is `dfa.step(q, s)`: guards are evaluated, never matched.

**Objectives about an action.** Because labels are action-unique, "`A` occurs" is exactly
"some label of `A` occurs" — unless an `A` event can carry *none* of its labels (`∅ ∈
letters(A)`): such an event is invisible to `F(labels of A)`, and every other action's
events look exactly like it. For exactly those actions
`with_hidden_labels` declares a hidden label `@A matches A when true`. The formula never
reads it, so the policy automaton and plain tables are unchanged; only objectives about `A`
read it. `action_objective` picks the labels accordingly, and its `reference` reads the
action name, so the oracle differential checks the choice rather than trusting it.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import combinations

import z3

from ..core import theory_ast as T
from ..core.policy import HIDDEN_PREFIX, EventLabel, is_hidden  # noqa: F401  (re-exported)
from .table import check
from .theory_z3 import Z3Context

Letter = frozenset[str]


def hidden_label(action: str) -> str:
    return f"{HIDDEN_PREFIX}{action}"


def letter_condition(policy, action: str, letter: Iterable[str],
                     over: Iterable[str]) -> T.Formula:
    """`cond[A, s]` over the declared formulas, registers left free."""
    schema = policy.event_table[action]
    over = frozenset(over)
    letter = frozenset(letter)
    parts = [schema.well_formed]
    for label in policy.labels_of(action):
        if label.name not in over:
            continue
        parts.append(label.when if label.name in letter else T.Not(label.when))
    return T.conjoin(*parts)


#: Per solver check while enumerating letters. Offline, and an `UNKNOWN` admits every subset
#: of the action's labels, so this is set high to make `UNKNOWN` rare.
LETTER_TIMEOUT_MS = 120_000


def _letter_order(own: Sequence[str]):
    rank = {name: i for i, name in enumerate(own)}
    return lambda letter: (len(letter), sorted(rank[name] for name in letter))


def letters_of(policy, action: str, over: Iterable[str], ctx: Z3Context | None = None, *,
               timeout_ms: int | None = LETTER_TIMEOUT_MS) -> tuple[Letter, ...]:
    """Every satisfiable letter of `action` over `labels(action) ∩ over`, smallest first.

    All-solutions enumeration with blocking clauses (M13.1): one solver holds `WF_A` and
    `b_l <-> cond_l` for each label; each model is one new letter, which is then excluded.
    That is `|letters(A)| + 1` checks, however many labels the action has.

    `UNKNOWN` admits every subset of the labels: an extra letter only costs a query later,
    a missing one would hide an edge.
    """
    over = frozenset(over)
    own = sorted(label.name for label in policy.labels_of(action) if label.name in over)
    key = (id(policy), action, tuple(own), timeout_ms)
    hit = _LETTERS.get(key)
    if hit is not None and hit[0] is policy:
        return hit[1]
    letters = _letters_of(policy, action, own, ctx or Z3Context(), timeout_ms)
    if len(_LETTERS) >= _LETTERS_MAX:
        _LETTERS.clear()
    _LETTERS[key] = (policy, letters)
    return letters


#: `letters_of` answers by (policy identity, action, its labels read, timeout). The answer
#: depends on nothing else, and every table of a policy asks it again for every action. The
#: policy is kept with its answer, so its id cannot be reused while the entry exists.
_LETTERS: dict[tuple, tuple[object, tuple[Letter, ...]]] = {}
_LETTERS_MAX = 4096


def _letters_of(policy, action: str, own: list[str], ctx: Z3Context,
                timeout_ms: int | None) -> tuple[Letter, ...]:
    order = _letter_order(own)
    solver = z3.Solver()
    if timeout_ms is not None:
        solver.set("timeout", timeout_ms)
    solver.add(ctx.formula(policy.event_table[action].well_formed))
    flags = {name: z3.Bool(f"letter!{name}") for name in own}   # `!` is not a policy name
    for label in policy.labels_of(action):
        if label.name in flags:
            solver.add(flags[label.name] == ctx.formula(label.when))
    found: list[Letter] = []
    while True:
        verdict = solver.check()
        if verdict == z3.unsat:
            return tuple(sorted(found, key=order))
        if verdict != z3.sat:
            return all_subsets(own)
        model = solver.model()
        letter = frozenset(name for name in own
                           if z3.is_true(model.eval(flags[name], model_completion=True)))
        found.append(letter)
        solver.add(z3.Or([z3.Not(flags[n]) if n in letter else flags[n] for n in own])
                   if own else z3.BoolVal(False))


def all_subsets(own: Sequence[str]) -> tuple[Letter, ...]:
    return tuple(frozenset(chosen) for size in range(len(own) + 1)
                 for chosen in combinations(own, size))


def letters_of_brute_force(policy, action: str, over: Iterable[str],
                           ctx: Z3Context | None = None) -> tuple[Letter, ...]:
    """The pre-M13 construction: one check per subset. A test oracle for `letters_of`."""
    ctx = ctx or Z3Context()
    own = sorted(label.name for label in policy.labels_of(action) if label.name in set(over))
    out = []
    for chosen in all_subsets(own):
        formula = letter_condition(policy, action, chosen, own)
        status, _ = check(ctx.formula(formula))
        if status != "UNSAT":
            out.append(chosen)
    return tuple(out)


@dataclass(frozen=True)
class ActionLetters:
    """`letters(A)` for every action over one label set `R`, and the edges they take."""

    relevant: frozenset[str]
    letters: dict[str, tuple[Letter, ...]]

    def project(self, labels: Iterable[str]) -> Letter:
        return frozenset(labels) & self.relevant

    def of(self, action: str) -> tuple[Letter, ...]:
        return self.letters[action]

    def edge(self, dfa, q: int, letter: Iterable[str]) -> int:
        """The successor of `q` on `letter`, by guard evaluation — never by letter equality."""
        target = dfa.step(q, self.project(letter))
        if target is None:                    # a complete DFA never does this
            raise AssertionError(f"no transition from q{q} on {sorted(letter)}")
        return target

    def exact(self, action: str) -> bool:
        """No other action can produce one of `action`'s letters, over `relevant`."""
        mine = set(self.letters[action])
        return all(not (mine & set(theirs))
                   for other, theirs in self.letters.items() if other != action)


def feasible_letters(policy, relevant: Iterable[str] | None = None) -> tuple[Letter, ...]:
    """Σ: every letter some event can carry, over `relevant` (by default `AP_Phi`), `End`
    excluded. The automaton is only ever run on these and `{End}` (M13, plan §8.1)."""
    letters = action_letters(policy, relevant)
    out: dict[Letter, None] = {}
    for action in sorted(letters.letters):
        out.update(dict.fromkeys(letters.of(action)))
    return tuple(out)


def action_letters(policy, relevant: Iterable[str] | None = None) -> ActionLetters:
    """The map over `relevant`, by default the labels the formula reads (`AP_Phi`)."""
    relevant = frozenset(policy.formula_propositions if relevant is None else relevant)
    ctx = Z3Context()
    return ActionLetters(relevant, {
        schema.name: letters_of(policy, schema.name, relevant, ctx)
        for schema in sorted(policy.events, key=lambda s: s.name)})


# --- hidden labels and objectives about actions ------------------------------------------


def unlabelled_actions(policy) -> tuple[str, ...]:
    """Actions whose events can carry none of their own labels (`∅ ∈ letters(A)`)."""
    ctx = Z3Context()
    out = []
    for schema in sorted(policy.events, key=lambda s: s.name):
        own = [label.name for label in policy.labels_of(schema.name)
               if not is_hidden(label.name)]
        if frozenset() in letters_of(policy, schema.name, own, ctx):
            out.append(schema.name)
    return tuple(out)


def with_hidden_labels(policy):
    """The policy plus `@A matches A when true` for every action that needs one.

    Idempotent. The formula is untouched, so `formula_propositions` — and with it the policy
    automaton and every plain table — is unchanged.
    """
    declared = {label.name for label in policy.labels}
    extra = []
    for action in unlabelled_actions(policy):
        name = hidden_label(action)
        if name in declared:
            continue
        schema = policy.event_table[action]
        extra.append(EventLabel(name, schema.signature, action, T.TRUE, schema.span))
    if not extra:
        return policy
    return replace(policy, labels=(*policy.labels, *extra))


def action_target(policy, action: str) -> tuple[str, ...]:
    """The labels that identify `action` in a policy prepared by `with_hidden_labels`."""
    hidden = hidden_label(action)
    if hidden in policy.propositions:
        return (hidden,)
    if action not in policy.event_table:
        raise KeyError(f"unknown action {action!r}")
    return tuple(sorted(label.name for label in policy.labels_of(action)
                        if not is_hidden(label.name)))


def action_objective_id(action: str, k: int | None = None) -> str:
    """The id of `action_objective(policy, action, k)`, without building it.

    What a table is stored and looked up under; the runtime uses it so that it never imports
    the objective module, which imports the automaton compiler.
    """
    name = f"{HIDDEN_PREFIX}{action}"
    return f"Eventually({name})" if k is None else f"WithinK({name},{k})"


def action_objective(policy, action: str, k: int | None = None):
    """`Eventually(@A)` (k None) or `WithinK(@A, k)` for a policy with its hidden labels."""
    from .objective import Eventually, WithinK
    target = action_target(policy, action)
    if k is None:
        return Eventually(target, action=action)
    return WithinK(target, k, action=action)
