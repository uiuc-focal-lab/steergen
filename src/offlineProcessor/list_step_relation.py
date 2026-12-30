"""M14 — the step relation for policies with list persistent variables (list channel only).

A list `L` of capacity k is k write-once slot registers `L#0 ... L#(k-1)`, filled in order
(`core.policy.slot`). With the slots counted as registers, everything M8 relies on still
holds: a mask is the set of bound registers, a step only ever moves a mask up, and a table
entry is a formula over `x@r` for the registers of its mask. What changes is small:

* **Masks** are only the prefix-filled ones: slot `L#i` bound implies `L#0..L#(i-1)` bound.
* **A list: one successor (F3).** An event with `+L`, from a mask where `L` holds n values
  and offering v, always appends: v fills `L#n`, so the step carries `y@L#n == v`.
  Duplicates are allowed, as the paper says ("writes its next empty slot"). From a full list
  (n = k) the event has no step, as a rebind with a different value has none (M6).
* **A set (`set L : S[k]`, F3): two successors.** The append skips a value already held, so
  the event either finds v there (*present*: the mask is unchanged) or does not (*fresh*:
  v fills `L#n`, if n < k). Which one happens depends on v, so the case is a condition on
  the step:

      present:  OR_{i<n}  v == x@L#i
      fresh:    AND_{i<n} v != x@L#i  and  y@L#n == v          (only when n < k)

  This was the only list semantics before F3.
* **`e in L`** is the disjunction of `e == L#i` over the slots filled *after* the step (the
  post-update store, as `concrete_step` reads it), written with slot register variables so
  M6's own lowering then maps each to `x@L#i` or `y@L#i`.
* **`len(L)`, `last(L)`, `prev(L)` (F3)** are decided by the post-update mask too: `len(L)`
  is the constant n, and `last(L)` / `prev(L)` are the slot registers `L#(n-1)` / `L#(n-2)`.
  When the list is too short the read is undefined, and the formula is replaced by the
  condition under which it is *definitely true* in Kleene's three-valued logic (`definite`),
  which is exactly what `core.evaluate` computes online. A formula with no undefined read
  keeps its shape.

`StepRelation` itself is not edited; this subclass overrides the mask set, the split, and
the letters it enumerates (`list_letters.letters_view`).
"""

from __future__ import annotations

from functools import cached_property
from itertools import combinations, product

from ..core import theory_ast as T
from ..core.policy import slot, uses_lists
from ..core.ports import EXTEND
from .list_letters import letters_view
from .naming import local_var, slice_var
from .step_relation import Mask, SchemaStep, StepRelation


def offered(schema: str, lst: str, sort) -> T.Var:
    """The value an event's `+L` port offers: implicitly existential, like a local, but not
    one of the event's declared locals (it is a payload field)."""
    return local_var(schema, f"+{lst}", sort)


class ListStepRelation(StepRelation):
    """`H` and `U` over prefix-filled masks, for a policy with at least one list."""

    def __init__(self, policy, dfa, *, reachable_only: bool = True) -> None:
        if not uses_lists(policy):
            raise ValueError("ListStepRelation is the list channel; this policy has no list")
        super().__init__(policy, dfa, reachable_only=reachable_only)
        self.lists: dict[str, tuple[object, int]] = dict(policy.list_table)
        self.scalars: tuple[str, ...] = self.registers
        for name, (sort, capacity) in self.lists.items():
            for i in range(capacity):
                self.sorts[slot(name, i)] = sort
        self.registers = tuple(sorted(self.sorts))

    # -- masks ------------------------------------------------------------------------

    @cached_property
    def all_masks(self) -> tuple[Mask, ...]:
        """Every (bound scalars, fill level per list), largest first: a linear extension of
        the lattice order, which is all the layered construction needs. `masks` keeps the
        reachable ones (`StepRelation.reachable`, over `cases`)."""
        fills = [[frozenset(slot(name, i) for i in range(n)) for n in range(capacity + 1)]
                 for name, (_, capacity) in sorted(self.lists.items())]
        out = []
        for size in range(len(self.scalars) + 1):
            for chosen in combinations(self.scalars, size):
                for parts in product(*fills):
                    out.append(frozenset(chosen).union(*parts))
        return tuple(sorted(out, key=lambda m: (-len(m), sorted(m))))

    def fill(self, mask: Mask, name: str) -> int:
        n = 0
        while slot(name, n) in mask:
            n += 1
        return n

    # -- one schema -------------------------------------------------------------------

    def extended(self, schema) -> tuple[str, ...]:
        return tuple(sorted(p.register for p in schema.signature.ports if p.mode == EXTEND))

    def cases(self, schema, before: Mask) -> list[tuple[Mask, dict[str, bool]]]:
        """Every (after, {list: fresh?}) this schema can take from `before`. A list append is
        always fresh (F3) and has no case from a full list; a set append is fresh or, when
        the set holds a value, present."""
        if not self.uses(schema) <= before:
            return []
        base = before | self.binds(schema)
        options = []
        for name in self.extended(schema):
            n, capacity = self.fill(before, name), self.lists[name][1]
            choices = [True] if n < capacity else []
            if self.policy.is_set(name) and n > 0:
                choices.append(False)
            options.append(choices)
        out = []
        for choice in product(*options):
            fresh = dict(zip(self.extended(schema), choice, strict=True))
            after = base | {slot(name, self.fill(before, name))
                            for name, new in fresh.items() if new}
            out.append((frozenset(after), fresh))
        return out

    def successor_mask(self, schema, before: Mask) -> Mask | None:
        raise TypeError("a set event can have two successor masks; use cases()")

    def successors(self, schema, before: Mask) -> tuple[Mask, ...]:
        return tuple(after for after, _ in self.cases(schema, before))

    def _upward(self, mask: Mask) -> tuple[Mask, ...]:
        found = {after for schema in self.policy.events
                 for after, _ in self.cases(schema, mask) if after != mask}
        return tuple(sorted(found, key=lambda m: (len(m), sorted(m))))

    def _build(self, schema, before: Mask, after: Mask) -> SchemaStep | None:
        chosen = [fresh for a, fresh in self.cases(schema, before) if a == after]
        if not chosen:
            return None
        (fresh,) = chosen
        value: dict[str, T.Var] = {
            r: (self.x(r) if r in before else self.y(r)) for r in after}
        local_sorts = dict(schema.locals)
        locals_ = tuple(local_var(schema.name, n, s) for n, s in schema.locals)

        def lower(formula: T.Formula) -> T.Formula:
            formula = self.expand_lists(formula, after)
            mapping: dict[T.Var, T.Term] = {}
            for var in T.free_vars(formula):
                if var.kind == T.SLICE:
                    mapping[var] = slice_var(var)
                elif var.kind == T.REGISTER:
                    mapping[var] = value[var.name]
                elif var.name in local_sorts:
                    mapping[var] = local_var(schema.name, var.name, var.sort)
            return T.substitute(formula, mapping)

        cases = []
        ports = [(p.register, value[p.register]) for p in schema.signature.ports
                 if p.mode != EXTEND]
        for name, new in fresh.items():
            v = offered(schema.name, name, self.lists[name][0])
            filled = [value[slot(name, i)] for i in range(self.fill(before, name))]
            if not self.policy.is_set(name):              # a list: always the next slot
                cases.append(T.Cmp("==", self.y(slot(name, len(filled))), v))
            elif new:
                cases.append(T.conjoin(*(T.Cmp("!=", v, s) for s in filled),
                                       T.Cmp("==", self.y(slot(name, len(filled))), v)))
            else:
                cases.append(T.disjoin(*(T.Cmp("==", v, s) for s in filled)))
            ports.append((name, v))
        labels = {label.name: lower(label.when)
                  for label in self.policy.labels_of(schema.name)}
        relation = T.conjoin(lower(schema.well_formed), *cases)
        new_values = tuple(self.y(r) for r in sorted(after - before))
        return SchemaStep(schema.name, before, after, relation, labels,
                          self.policy.propositions, locals_, new_values, tuple(ports))

    def expand_lists(self, formula: T.Formula, mask: Mask) -> T.Formula:
        """Every list read of `formula` decided by `mask` (the post-update one): `e in L` as
        equalities over the filled slots, `len(L)` as a constant, `last(L)` / `prev(L)` as a
        slot register. With an undefined `last`/`prev`, the condition under which the formula
        is definitely true (`definite`)."""
        if self.undefined_reads(formula, mask):
            return self.definite(formula, mask)[0]
        return self.expand_membership(formula, mask)

    def undefined_reads(self, formula: T.Formula, mask: Mask) -> bool:
        return any(isinstance(r, T.ListLast) and self.fill(mask, r.lst.name) <= r.back
                   for r in T.list_reads(formula))

    def lower_term(self, term: T.Term, mask: Mask) -> T.Term | None:
        """`term` with its list reads decided by `mask`; None if one is undefined."""
        if isinstance(term, T.ListLen):
            return T.Const(self.fill(mask, term.lst.name), T.INT)
        if isinstance(term, T.ListLast):
            n = self.fill(mask, term.lst.name)
            if n <= term.back:
                return None
            return T.Var(slot(term.lst.name, n - 1 - term.back), term.sort, T.REGISTER)
        if isinstance(term, T.Arith):
            left, right = self.lower_term(term.left, mask), self.lower_term(term.right, mask)
            return None if left is None or right is None else \
                T.Arith(term.op, left, right, term.sort)
        if isinstance(term, T.Neg):
            inner = self.lower_term(term.operand, mask)
            return None if inner is None else T.Neg(inner, term.sort)
        return term

    def lower_atom(self, atom: T.Formula, mask: Mask) -> T.Formula | None:
        """One atom with its list reads decided by `mask`; None if it reads an undefined
        value."""
        if isinstance(atom, T.Cmp):
            left, right = self.lower_term(atom.left, mask), self.lower_term(atom.right, mask)
            return None if left is None or right is None else T.Cmp(atom.op, left, right)
        if isinstance(atom, T.InSet):
            term = self.lower_term(atom.term, mask)
            return None if term is None else T.InSet(term, atom.values)
        if isinstance(atom, T.InRegex):
            term = self.lower_term(atom.term, mask)
            return None if term is None else T.InRegex(term, atom.regex, atom.pattern)
        if isinstance(atom, T.BoolVar):
            term = self.lower_term(atom.term, mask)
            if term is None:
                return None
            return T.BoolConst(bool(term.value)) if isinstance(term, T.Const) else T.BoolVar(term)
        if isinstance(atom, T.InList):
            return self.expand_membership(atom, mask)
        return atom                                  # BoolConst

    def definite(self, formula: T.Formula, mask: Mask) -> tuple[T.Formula, T.Formula]:
        """(definitely true, definitely false) under Kleene's strong three-valued logic,
        where an atom reading an undefined `last`/`prev` is unknown. `core.evaluate` raises
        `Undefined` exactly when neither holds, and every caller reads that as false, so the
        first component is the formula's meaning at this mask."""
        if isinstance(formula, T.Not):
            yes, no = self.definite(formula.operand, mask)
            return no, yes
        if isinstance(formula, (T.And, T.Or)):
            parts = [self.definite(f, mask) for f in formula.operands]
            yes = [p[0] for p in parts]
            no = [p[1] for p in parts]
            if isinstance(formula, T.And):
                return T.conjoin(*yes), T.disjoin(*no)
            return T.disjoin(*yes), T.conjoin(*no)
        atom = self.lower_atom(formula, mask)
        if atom is None:
            return T.FALSE, T.FALSE
        return atom, T.Not(atom)

    def expand_membership(self, formula: T.Formula, mask: Mask) -> T.Formula:
        """`e in L` as `OR_i e == L#i` over the slots of `mask` (false when none)."""
        if isinstance(formula, (T.Cmp, T.InSet, T.InRegex, T.BoolVar)) \
                and T.list_reads(formula):
            return self.lower_atom(formula, mask)    # defined here (`expand_lists` checked)
        if isinstance(formula, T.InList):
            name = formula.lst.name
            term = self.lower_term(formula.term, mask)   # only `len` can be in it (typecheck)
            slots = [T.Var(slot(name, i), formula.lst.sort, T.REGISTER)
                     for i in range(self.fill(mask, name))]
            return T.disjoin(*(T.Cmp("==", term, s) for s in slots))
        if isinstance(formula, T.Not):
            return T.Not(self.expand_membership(formula.operand, mask))
        if isinstance(formula, T.And):
            return T.And(tuple(self.expand_membership(f, mask) for f in formula.operands))
        if isinstance(formula, T.Or):
            return T.Or(tuple(self.expand_membership(f, mask) for f in formula.operands))
        return formula

    # -- letters ----------------------------------------------------------------------

    def action_letters(self, action: str) -> tuple[frozenset[str], ...]:
        """Over the letter view, where membership is a free Boolean (`list_letters`)."""
        if action not in self._letters:
            from .letters import letters_of
            self._letters[action] = letters_of(letters_view(self.policy), action, self._read)
        return self._letters[action]
