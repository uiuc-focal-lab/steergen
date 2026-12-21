"""M6 — the symbolic step relation (spec §6.1), split into `H_B` and `U_{B,B'}` (§6.3).

One event of schema `S`, taken from a configuration with register mask `B`, is described by
a quantifier-free theory formula over three kinds of variable:

    x@r            the value already stored in r, for r in B          (PARAM)
    y@r            the value a fresh bind writes into r, r in B' - B   (REGISTER)
    l@S@name       a local value of the event                          (LOCAL)

Locals and fresh values are *implicitly existential*: every consumer asks satisfiability,
and a free variable of a satisfiability query is existential. Consumers that conjoin two
steps must freshen the locals first (`rename(..., kinds={LOCAL})`); `y@r` never needs it,
because a write-once register is bound at most once along any path.

Three choices here are load-bearing, and each is a test:

1. **Labels are substituted, not guessed.** The spec warns that encoding a label as a free
   Boolean `a@A` with a one-directional constraint lets a solver omit a triggering label or
   invent a discharging one, and asks for the biconditional `a@A <-> Match_A`. Substituting
   `Match_A` for `A` in the DFA guard *is* that biconditional with `a@A` eliminated, so the
   unsound encodings cannot be written at all.
2. **A register denotes its post-update value**, exactly as in `concrete_step.environment`:
   `x@r` if r was bound before, `y@r` if this event binds it. A port on an already-bound
   register reads `x@r` — a re-bind with a *different* value is not an event, so it simply
   has no representation.
3. **`End` is not an ordinary label.** Every guard is read with `End := false`; `End` enters
   the offline construction only through `Terminal(q)`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

from ..core import theory_ast as T
from ..core.dfa import END, GAnd, GFalse, GNot, GOr, GProp, GTrue, Guard
from ..core.ports import BIND, EXTEND, USE
from ..core.sorts import Sort
from .naming import local_var, slice_sorts, slice_var, x_var, y_var

Mask = frozenset[str]


class UnknownLabelError(LookupError):
    """A guard reads a label that has no meaning here: it was never declared or computed.

    Reading it as false would be silent and wrong whenever the label can in fact hold, and an
    oracle sharing the same omission would agree — so it is an error (M9c.0).
    """


def guard_formula(guard: Guard, meaning: Mapping[str, T.Formula]) -> T.Formula:
    """A DFA guard with every proposition replaced by the formula that decides it.

    `meaning` must cover every proposition the guard reads. A label this event cannot carry
    is present as an explicit `FALSE`; a name with no entry at all raises.
    """
    if isinstance(guard, GTrue):
        return T.TRUE
    if isinstance(guard, GFalse):
        return T.FALSE
    if isinstance(guard, GProp):
        if guard.name not in meaning:
            raise UnknownLabelError(
                f"a guard reads {guard.name!r}, which has no meaning for this step; "
                f"known: {', '.join(sorted(meaning))}")
        return meaning[guard.name]
    if isinstance(guard, GNot):
        return _not(guard_formula(guard.operand, meaning))
    if isinstance(guard, GAnd):
        return T.conjoin(*(guard_formula(g, meaning) for g in guard.operands))
    if isinstance(guard, GOr):
        return T.disjoin(*(guard_formula(g, meaning) for g in guard.operands))
    raise TypeError(f"not a guard: {guard!r}")


def _not(formula: T.Formula) -> T.Formula:
    if formula == T.TRUE:
        return T.FALSE
    if formula == T.FALSE:
        return T.TRUE
    return T.Not(formula)


@dataclass(frozen=True)
class SchemaStep:
    """One schema, taken from mask `before` to mask `after`: everything but the guard."""

    schema: str
    before: Mask
    after: Mask
    relation: T.Formula                  # well_formed, registers and locals substituted
    labels: Mapping[str, T.Formula]      # this schema's labels -> Match formula, same substitution
    declared: frozenset[str]             # every declared label name, this schema's or not
    locals: tuple[T.Var, ...]            # the event's local variables (template names)
    fresh: tuple[T.Var, ...]             # y@r for every r in after - before
    ports: tuple[tuple[str, T.Var], ...] # payload field -> the variable holding its value

    def enabled(self, guard: Guard) -> T.Formula:
        """This event is well-formed and its exact label set satisfies `guard`.

        A declared label of another schema is explicitly false: label names are unique and
        each matches one action, so this event can never carry it.
        """
        meaning: dict[str, T.Formula] = dict.fromkeys(self.declared, T.FALSE)
        meaning.update(self.labels)
        meaning[END] = T.FALSE
        return T.conjoin(self.relation, guard_formula(guard, meaning))


class StepRelation:
    """`H_B[q,q'](x_B)` and `U_{B,B'}[q,q'](x_B, y_{B'-B})` for a policy and its DFA."""

    def __init__(self, policy, dfa, *, reachable_only: bool = True) -> None:
        self.policy = policy
        self.dfa = dfa
        #: Tabulate only the masks reachable from the empty store (F1). False restores the
        #: full lattice, kept for measurement and for the tests that compare the two.
        self.reachable_only = reachable_only
        self.sorts: dict[str, Sort] = dict(policy.register_sorts)
        self.registers: tuple[str, ...] = tuple(sorted(self.sorts))
        #: The slice variables (`s@id`, or `s@id.<i>` per tuple component) and their sorts.
        self.slice_sorts: dict[str, Sort] = slice_sorts(policy)
        self._steps: dict[tuple[str, Mask, Mask], SchemaStep | None] = {}
        self._letters: dict[str, tuple[frozenset[str], ...]] = {}
        self._closures: dict[Mask, frozenset[Mask]] = {}
        self._by_target: dict[tuple[str, int], dict[int, tuple[frozenset[str], ...]]] = {}
        self._step_lists: dict[tuple[Mask, Mask], tuple[SchemaStep, ...]] = {}
        self._guards: dict[int, dict[int, Guard]] = {}
        self._from: dict[tuple, dict[int, list[tuple[tuple, T.Formula]]]] = {}
        self._owns: dict[tuple, tuple[str, ...]] = {}
        self._upward_cache: dict[Mask, tuple[Mask, ...]] = {}
        self._edge_targets: dict[tuple, list[int]] = {}
        self._parts: dict[tuple, T.Formula] = {}

    # -- masks ----------------------------------------------------------------------

    @cached_property
    def all_masks(self) -> tuple[Mask, ...]:
        """Every subset of the registers, largest first — the order §6.3 processes them."""
        out = [frozenset(c) for size in range(len(self.registers), -1, -1)
               for c in combinations(self.registers, size)]
        return tuple(out)

    def reachable_from(self, start: Mask) -> frozenset[Mask]:
        """`start` and every mask a sequence of events can move it to (cached)."""
        if start not in self._closures:
            seen = {start}
            frontier = [start]
            while frontier:
                mask = frontier.pop()
                for schema in self.policy.events:
                    for after in self.successors(schema, mask):
                        if after not in seen:
                            seen.add(after)
                            frontier.append(after)
            self._closures[start] = frozenset(seen)
        return self._closures[start]

    @cached_property
    def reachable(self) -> frozenset[Mask]:
        """The masks some accepted event sequence can leave a slice in (F1).

        The least set holding the empty mask and closed under `successors`. It is syntactic:
        which masks a schema connects depends only on its ports. It over-approximates the
        bound sets of committed stores — a slice starts empty, only an accepted event changes
        its store, and an accepted event moves the mask exactly as `successors` says (an
        unbound read is refused, a re-bind with the same value leaves the mask as it is) — so
        no query ever reads a mask outside it. It is closed under `successors`, so every
        upward step taken from one of its masks lands on another, and the layered
        construction computes the same entries on it as on the full lattice.
        """
        return self.reachable_from(frozenset())

    @cached_property
    def masks(self) -> tuple[Mask, ...]:
        """The masks the table holds, in `all_masks` order: the reachable ones, or all of
        them when `reachable_only` is off."""
        if not self.reachable_only:
            return self.all_masks
        return tuple(m for m in self.all_masks if m in self.reachable)

    def x(self, register: str) -> T.Var:
        return x_var(register, self.sorts[register])

    def y(self, register: str) -> T.Var:
        return y_var(register, self.sorts[register])

    def params(self, mask: Mask) -> tuple[T.Var, ...]:
        return tuple(self.x(r) for r in sorted(mask))

    # -- one schema ------------------------------------------------------------------

    def binds(self, schema) -> frozenset[str]:
        return frozenset(p.register for p in schema.signature.ports if p.mode == BIND)

    def uses(self, schema) -> frozenset[str]:
        return frozenset(p.register for p in schema.signature.ports if p.mode == USE)

    def successor_mask(self, schema, before: Mask) -> Mask | None:
        """The mask after this schema fires from `before`, or None if it cannot fire.

        Static: bind/use sets are fixed per schema, so which mask pairs a schema connects is
        decided syntactically, and most pairs have no schema at all.
        """
        if any(p.mode == EXTEND for p in schema.signature.ports):
            raise TypeError(f"{schema.name} extends a list: the plain relation has no slots "
                            "for it; build the relation with `channel.relation_for`")
        if not self.uses(schema) <= before:
            return None
        return before | self.binds(schema)

    def successors(self, schema, before: Mask) -> tuple[Mask, ...]:
        """Every mask this schema can move `before` to: none or one here; a list event can
        have two (`ListStepRelation.cases`)."""
        after = self.successor_mask(schema, before)
        return () if after is None else (after,)

    def schema_step(self, schema, before: Mask, after: Mask) -> SchemaStep | None:
        key = (schema.name, before, after)
        if key not in self._steps:
            self._steps[key] = self._build(schema, before, after)
        return self._steps[key]

    def _build(self, schema, before: Mask, after: Mask) -> SchemaStep | None:
        if self.successor_mask(schema, before) != after:
            return None
        value: dict[str, T.Var] = {
            r: (self.x(r) if r in before else self.y(r)) for r in after}
        local_sorts = dict(schema.locals)
        locals_ = tuple(local_var(schema.name, n, s) for n, s in schema.locals)

        def lower(formula: T.Formula) -> T.Formula:
            mapping: dict[T.Var, T.Term] = {}
            for var in T.free_vars(formula):
                if var.kind == T.SLICE:
                    mapping[var] = slice_var(var)
                elif var.kind == T.REGISTER:
                    mapping[var] = value[var.name]
                elif var.name in local_sorts:
                    mapping[var] = local_var(schema.name, var.name, var.sort)
            return T.substitute(formula, mapping)

        labels = {label.name: lower(label.when)
                  for label in self.policy.labels_of(schema.name)}
        ports = tuple((p.register, value[p.register]) for p in schema.signature.ports)
        fresh = tuple(self.y(r) for r in sorted(after - before))
        return SchemaStep(schema.name, before, after, lower(schema.well_formed),
                          labels, self.policy.propositions, locals_, fresh, ports)

    def schema_steps(self, before: Mask, after: Mask) -> tuple[SchemaStep, ...]:
        """Every schema step from `before` to `after`, by schema name (cached)."""
        key = (before, after)
        if key not in self._step_lists:
            out = []
            for schema in sorted(self.policy.events, key=lambda s: s.name):
                step = self.schema_step(schema, before, after)
                if step is not None:
                    out.append(step)
            self._step_lists[key] = tuple(out)
        return self._step_lists[key]

    # -- the two families --------------------------------------------------------------

    def guards(self, q: int) -> dict[int, Guard]:
        """Outgoing guards of `q`, merged per target (cached: the automaton is immutable;
        callers must not change the dict)."""
        if q not in self._guards:
            merged: dict[int, list[Guard]] = {}
            for transition in self.dfa.outgoing(q):
                merged.setdefault(transition.target, []).append(transition.guard)
            self._guards[q] = {target: (gs[0] if len(gs) == 1 else GOr(tuple(gs)))
                               for target, gs in merged.items()}
        return self._guards[q]

    def relation(self, before: Mask, after: Mask, q: int, target: int) -> T.Formula:
        """`H` when `after == before`, `U` otherwise: a disjunction over schemas."""
        guard = self.guards(q).get(target)
        if guard is None:
            return T.FALSE
        steps = self.schema_steps(before, after)
        if self.dfa.alphabet is not None:
            return T.disjoin(*(self._by_letters(step, q, target) for step in steps))
        return T.disjoin(*(step.enabled(guard) for step in steps))

    # -- per letter (M13.5) ----------------------------------------------------------------

    @cached_property
    def _read(self) -> frozenset[str]:
        read = self.dfa.propositions - {END}
        unknown = read - self.policy.propositions
        if unknown:
            raise UnknownLabelError(
                f"the automaton reads {', '.join(sorted(unknown))}, which the policy does not "
                "declare; reading it as false would hide an edge")
        return read

    def action_letters(self, action: str) -> tuple[frozenset[str], ...]:
        """`letters(A)` over the labels the automaton reads (cached)."""
        if action not in self._letters:
            from .letters import letters_of
            self._letters[action] = letters_of(self.policy, action, self._read)
        return self._letters[action]

    def _by_letters(self, step: SchemaStep, q: int, target: int) -> T.Formula:
        """`step` is enabled and its letter leads `q` to `target`: the disjunction, over the
        letters σ of the action with `delta(q, σ) = target`, of "exactly σ".

        Equivalent to `step.enabled(guard)`: an event carries exactly one subset of its own
        labels, so the guard holds iff one of the subsets it accepts is the exact one, and a
        subset outside `letters(A)` has an unsatisfiable exact condition by definition.
        Smaller, because a letter's condition mentions only this action's labels once.
        """
        leading = [s for s in self.action_letters(step.schema) if self.dfa.step(q, s) == target]
        if not leading:
            return T.FALSE
        own = sorted(name for name in step.labels if name in self._read)
        exact = [T.conjoin(*(step.labels[name] if name in letter else _not(step.labels[name])
                             for name in own))
                 for letter in leading]
        return T.conjoin(step.relation, T.disjoin(*exact))

    def letter_parts(self, before: Mask, after: Mask, q: int, target: int
                     ) -> list[tuple[tuple, T.Formula]] | None:
        """`relation(before, after, q, target)` as its disjuncts: one per schema step and
        letter σ of that schema with `delta(q, σ) = target`, each `step.relation ∧ exactly σ`.

        The disjunction of the formulas is `relation(...)` itself (`_by_letters`, unfolded).
        Each comes with a key — schema, masks, the labels it reads, the letter — that fixes
        the formula for this relation's policy, whatever `q` and `target` are: an automaton
        edge only decides *which* parts it has. None without an alphabet, where the edge is
        not built per letter.
        """
        if self.dfa.alphabet is None:
            return None
        if self.guards(q).get(target) is None:
            return []
        return self._parts_from(before, after, q).get(target, [])

    def edge_targets(self, before: Mask, after: Mask, q: int) -> list[int] | tuple[int, ...]:
        """The targets of `q`, in `targets` order, whose edge from `before` to `after` can be
        other than `false` (cached). With an alphabet that is every target some part leads
        to: an edge no letter of any step takes is `relation(...) = false` (`_by_letters`).
        Without one, every target."""
        if self.dfa.alphabet is None:
            return tuple(self.targets(q))
        key = (before, after, q)
        if key not in self._edge_targets:
            parts = self._parts_from(before, after, q)
            self._edge_targets[key] = [t for t in self.targets(q) if parts.get(t)]
        return self._edge_targets[key]

    def _parts_from(self, before: Mask, after: Mask, q: int
                    ) -> dict[int, list[tuple[tuple, T.Formula]]]:
        """`letter_parts` for every target of `q` at once (cached; callers must not change
        the lists): one pass over the steps and their letters, in the same order — steps by
        schema name, then each step's letters in `action_letters` order."""
        key = (before, after, q)
        if key not in self._from:
            out: dict[int, list[tuple[tuple, T.Formula]]] = {}
            for step in self.schema_steps(before, after):
                own = self._own(step)
                for target, letters in self._letters_to(step.schema, q).items():
                    parts = out.setdefault(target, [])
                    for letter in letters:
                        parts.append(self._part(step, before, after, own, letter))
            self._from[key] = out
        return self._from[key]

    def _own(self, step: SchemaStep) -> tuple[str, ...]:
        """The labels of `step` the automaton reads, sorted (cached per step)."""
        key = (step.schema, step.before, step.after)
        if key not in self._owns:
            self._owns[key] = tuple(sorted(name for name in step.labels if name in self._read))
        return self._owns[key]

    def _part(self, step: SchemaStep, before: Mask, after: Mask, own: tuple[str, ...],
              letter: frozenset[str]) -> tuple[tuple, T.Formula]:
        key = (step.schema, before, after, own, letter)
        formula = self._parts.get(key)
        if formula is None:
            exact = T.conjoin(*(step.labels[name] if name in letter
                                else _not(step.labels[name]) for name in own))
            formula = self._parts[key] = T.conjoin(step.relation, exact)
        return key, formula

    def all_letter_parts(self):
        """Every part any edge of this relation can have: for each table mask and each mask
        one event reaches from it, each schema step and each of its letters — the keys and
        formulas `letter_parts` gives, without walking the automaton."""
        for before in self.masks:
            for after in (before, *self.upward(before)):
                for step in self.schema_steps(before, after):
                    own = self._own(step)
                    for letter in self.action_letters(step.schema):
                        yield self._part(step, before, after, own, letter)

    def _letters_to(self, action: str, q: int) -> dict[int, tuple[frozenset[str], ...]]:
        """The letters of `action`, grouped by the state they take `q` to (cached), in the
        order `action_letters` lists them."""
        key = (action, q)
        if key not in self._by_target:
            grouped: dict[int, list[frozenset[str]]] = {}
            for letter in self.action_letters(action):
                target = self.dfa.step(q, letter)
                if target is not None:
                    grouped.setdefault(target, []).append(letter)
            self._by_target[key] = {t: tuple(ls) for t, ls in grouped.items()}
        return self._by_target[key]

    def H(self, mask: Mask, q: int, target: int) -> T.Formula:
        return self.relation(mask, mask, q, target)

    def U(self, before: Mask, after: Mask, q: int, target: int) -> T.Formula:
        if not before < after:
            raise ValueError("U needs a strict superset")
        return self.relation(before, after, q, target)

    def upward(self, mask: Mask) -> tuple[Mask, ...]:
        """Strict supersets of `mask` that some schema can reach in one event (cached)."""
        if mask not in self._upward_cache:
            self._upward_cache[mask] = self._upward(mask)
        return self._upward_cache[mask]

    def _upward(self, mask: Mask) -> tuple[Mask, ...]:
        found = set()
        for schema in self.policy.events:
            after = self.successor_mask(schema, mask)
            if after is not None and after != mask:
                found.add(after)
        return tuple(sorted(found, key=lambda m: (len(m), sorted(m))))

    def targets(self, q: int) -> Iterable[int]:
        return sorted(self.guards(q))
