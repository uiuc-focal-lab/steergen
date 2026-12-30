"""F6 — game extendability: the agent against an adversarial environment.

`coreach.py` asks whether *some* continuation reaches an accepting state, so every event,
tool results included, is chosen cooperatively. Here the policy's `response c -> r1 | ... | rn`
lines split the events: each `r` is the environment's, and every other event is the agent's.
An agent event `c` with a response is always followed by exactly one of its `r`s, and the
environment chooses which one and with what values. The question becomes whether the agent
has a strategy that reaches an accepting state whatever the environment does (reachability
game; the agent alone ends the trace).

Positions, per slice: an agent position `(q, B, x_B)`, and, after the agent's call `c`, an
environment position `(c, q, B, x_B)`. Two families of entries:

    A[q, B](x_B)     the agent, to move at q, can force acceptance
    E[c][q, B](x_B)  c has just moved the automaton to q, and whatever answers it, the agent
                     can still force acceptance

    A_0[q]     = Terminal(q)                    E_0[c][q] = false
    A_{i+1}[q] = Terminal(q) ∨ OR_{agent c, B', q'}  ∃l,y. Step_c(q→q') ∧ T_c[q', B']
                 T_c = E_i[c] if c has a response, A_i otherwise (lifted when B' > B)
    E_{i+1}[c][q] = AND_{r ∈ R(c)}  ∀l,y. WF_r → OR_{B'', q''} Step_r(q→q'') ∧ A_i[q'', B'']
                    ∧ ∃l,y. OR_{r ∈ R(c)} WF_r          (some answer is possible)

Why the layered construction survives (FEATURES_PLAN F6): B only grows, whoever binds. With
`x_B` fixed, locals are fresh at every step, so inside a layer the game is a reachability game
on the finite arena `Q ∪ (calls × Q)`; its attractor is reached within that many rounds, and
reachability games are positionally determined, so entries over positions are exact. An
upward move reads the already-solved entry of the higher layer, as in `coreach.py`.

Rules kept from `coreach.py`: never mark visited (entries are disjunctions of strategies under
different valuations); entries are formulas over `x_B` and the slice id.

Rules of the game construction, each a test:

1. **Quantify per result event.** `AND_r ∀v_r` is not `∀v. OR_r ...`: the shared names
   `y@reg` would let one event's well-formed valuation be "won" by another event's edge.
2. **The environment side quantifies over the whole step, not per automaton edge.** A letter
   with no transition (a violation) contributes no disjunct, so the environment can win by
   producing it. Writing `AND_{q''} ∀v. Step → A` instead would silently drop those letters.
3. **A call nothing can answer is losing** (`∃ WF` conjunct), never vacuously winning.
4. **Every entry is closed** apart from `x_B` and the slice id. An `∃` or `∀` that elimination
   cannot remove stays as an explicit quantifier (exact; the online query then needs a solver
   call, counted in `GameStats.quantified`), never as a free variable: a free variable is read
   as an outermost `∃`, which is wrong under a `∀`.
5. **`|positions|` rounds are exact; early stopping is only an optimisation.**
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import z3

from ..core import theory_ast as T
from .naming import is_slice_name
from .reduce import Reduction, eliminate, has_quantifier, implies
from .step_relation import Mask, StepRelation
from .symbolic import Z3Steps
from .table import X_PREFIX, CoReachStats, CoReachTable, free_constants
from .z3walk import is_false, mk_and, mk_or, same

__all__ = ["GameTable", "GameStats", "compute_game_coreach", "split_events"]


@dataclass
class GameStats(CoReachStats):
    #: Entries that kept an explicit quantifier because elimination could not remove it.
    quantified: int = 0
    #: Positions per layer: |Q| agent positions and |Q| per answered call.
    positions: int = 0


@dataclass
class GameTable:
    """`agent` is a `CoReachTable` of `A` (what every consumer of a plain table reads);
    `environment[c]` one of `E[c]`, read by the guard right after the agent's call `c`."""

    agent: CoReachTable
    environment: dict[str, CoReachTable] = field(default_factory=dict)


def split_events(policy) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """(agent events, call -> its result events). Every event not named as a result is the
    agent's; a policy with no `response` line is all agent, and its game is the cooperative
    construction without environment moves."""
    responses = dict(getattr(policy, "responses", ()))
    env = {r for rs in responses.values() for r in rs}
    agent = tuple(sorted(e.name for e in policy.events if e.name not in env))
    return agent, responses


def compute_game_coreach(relation: StepRelation, *, optimize: bool = True,
                         pinned: dict[int, dict[Mask, z3.BoolRef]] | None = None,
                         letter_qe=None) -> GameTable:
    """The game tables over `relation`. `pinned` fixes the agent entries of some states for
    every mask, as in `compute_coreach` (an objective product's settled states read the
    plain *game* table). `letter_qe` is accepted for a uniform signature and not used."""
    del letter_qe
    return _Game(relation, optimize, pinned or {}).run()


class _Game:
    def __init__(self, relation: StepRelation, optimize: bool, pinned) -> None:
        self.relation = relation
        self.optimize = optimize
        self.pinned = pinned
        self.steps = Z3Steps(relation)
        self.ctx = self.steps.ctx
        self.policy = relation.policy
        self.agent_events, self.responses = split_events(self.policy)
        schemas = self.policy.event_table
        self.schemas = schemas
        self.calls = tuple(sorted(self.responses))
        self.states = tuple(sorted(relation.dfa.states))
        self.terminal = relation.dfa.terminal_states()
        self.reduction = Reduction()
        self.stats = GameStats(reduction=self.reduction)
        self.A: dict[tuple[int, Mask], z3.BoolRef] = {}
        self.E: dict[tuple[str, int, Mask], z3.BoolRef] = {}
        self._parts: dict[tuple, z3.BoolRef] = {}
        self._wf: dict[tuple, z3.BoolRef] = {}
        self._closed: dict[tuple, z3.BoolRef] = {}

    # -- formulas ------------------------------------------------------------------------

    def part(self, schema: str, before: Mask, after: Mask, q: int, target: int):
        """This schema fires from `before` to `after`, and its letter takes q to target."""
        key = (schema, before, after, q, target)
        if key not in self._parts:
            rel = self.relation
            step = rel.schema_step(self.schemas[schema], before, after)
            guard = rel.guards(q).get(target)
            if step is None or guard is None:
                formula = T.FALSE
            elif rel.dfa.alphabet is not None:
                formula = rel._by_letters(step, q, target)
            else:
                formula = step.enabled(guard)
            self._parts[key] = z3.simplify(self.ctx.formula(formula))
        return self._parts[key]

    def well_formed(self, schema: str, before: Mask, after: Mask):
        """This schema can fire from `before` to `after` (no automaton)."""
        key = (schema, before, after)
        if key not in self._wf:
            step = self.relation.schema_step(self.schemas[schema], before, after)
            self._wf[key] = (z3.BoolVal(False) if step is None
                             else z3.simplify(self.ctx.formula(step.relation)))
        return self._wf[key]

    def exists(self, expr):
        """`∃` every constant of `expr` but `x_B` and the slice id; closed (rule 4)."""
        expr = z3.simplify(expr)
        variables = _open(expr)
        if not variables:
            return expr
        reduced, kept = eliminate(expr, variables, self.reduction)
        if kept:
            self.stats.quantified += 1
            reduced = z3.Exists(list(kept), reduced)
        return z3.simplify(reduced)

    def forall(self, expr):
        return z3.simplify(z3.Not(self.exists(z3.Not(expr))))

    # -- the two moves -------------------------------------------------------------------

    def successors(self, schema: str, mask: Mask) -> tuple[Mask, ...]:
        return self.relation.successors(self.schemas[schema], mask)

    def agent_value(self, q: int, mask: Mask, A, E) -> z3.BoolRef:
        """`A_{i+1}[q, mask]`, reading same-layer entries from `A`, `E` (round i) and higher
        layers from the solved tables."""
        disjuncts = [z3.BoolVal(q in self.terminal)]
        for c in self.agent_events:
            for after in self.successors(c, mask):
                for target in self.relation.targets(q):
                    step = self.part(c, mask, after, q, target)
                    if is_false(step):
                        continue
                    onward = self.lookup(c, target, mask, after, A, E)
                    if is_false(onward):
                        continue
                    disjuncts.append(self.exists(mk_and(step, onward)))
        return z3.simplify(mk_or(*disjuncts))

    def lookup(self, c: str, target: int, mask: Mask, after: Mask, A, E):
        """What must hold after the agent's `c` lands at (target, after)."""
        if c in self.responses:
            value = E[(c, target)] if after == mask else self.E[(c, target, after)]
        else:
            value = A[target] if after == mask else self.A[(target, after)]
        return self.steps.lift(value, mask, after)

    def environment_value(self, c: str, q: int, mask: Mask, A) -> z3.BoolRef:
        """`E_{i+1}[c][q, mask]` (rules 1–3)."""
        possible = []
        conjuncts = []
        for r in self.responses[c]:
            wf, body = [], []
            for after in self.successors(r, mask):
                wf.append(self.well_formed(r, mask, after))
                for target in self.relation.targets(q):
                    step = self.part(r, mask, after, q, target)
                    if is_false(step):
                        continue
                    onward = A[target] if after == mask else self.A[(target, after)]
                    onward = self.steps.lift(onward, mask, after)
                    if not is_false(onward):
                        body.append(mk_and(step, onward))
            if not wf:
                continue
            fires = mk_or(*wf)
            possible.append(fires)
            conjuncts.append(self.forall(z3.Implies(fires, mk_or(*body))))
        if not possible:
            return z3.BoolVal(False)
        some = self.exists(mk_or(*possible))
        return z3.simplify(mk_and(*conjuncts, some))

    # -- the layers ----------------------------------------------------------------------

    def run(self) -> GameTable:
        started = time.perf_counter()
        rel = self.relation
        self.stats.masks_total = len(rel.all_masks)
        positions = len(self.states) * (1 + len(self.calls))
        self.stats.positions = positions
        free = [q for q in self.states if q not in self.pinned]
        for mask in rel.masks:                         # largest first
            self.stats.masks += 1
            A = {q: z3.BoolVal(q in self.terminal) for q in free}
            A.update({q: self.pinned[q][mask] for q in self.pinned})
            E = {(c, q): z3.BoolVal(False) for c in self.calls for q in self.states}
            for _ in range(positions):
                self.stats.rounds += 1
                A2 = dict(A)
                for q in free:
                    A2[q] = self.agent_value(q, mask, A, E)
                E2 = {(c, q): self.environment_value(c, q, mask, A)
                      for c in self.calls for q in self.states}
                unchanged = (all(same(A2[q], A[q]) for q in self.states)
                             and all(same(E2[k], E[k]) for k in E))
                if self.optimize and not unchanged and _closed_all(A, A2, E, E2):
                    unchanged = (all(_equivalent(A2[q], A[q]) for q in self.states)
                                 and all(_equivalent(E2[k], E[k]) for k in E))
                    self.reduction.fixpoints += unchanged
                if self.optimize and unchanged:
                    self.stats.early_stops += 1
                    break
                A, E = A2, E2
            for q in self.states:
                self.A[(q, mask)] = A[q]
                for c in self.calls:
                    self.E[(c, q, mask)] = E[(c, q)]
        self.stats.seconds = time.perf_counter() - started

        def table(entries):
            return CoReachTable(dict(rel.sorts), self.states, entries, self.terminal,
                                self.stats, self.ctx, slice_sorts=dict(rel.slice_sorts))

        environment = {c: table({(q, m): self.E[(c, q, m)]
                                 for q in self.states for m in rel.masks})
                       for c in self.calls}
        return GameTable(table(dict(self.A)), environment)


def _open(expr) -> list:
    return [c for name, c in free_constants(expr).items()
            if not name.startswith(X_PREFIX) and not is_slice_name(name)]


def _closed_all(A, A2, E, E2) -> bool:
    return not any(has_quantifier(e) for e in (*A.values(), *A2.values(),
                                               *E.values(), *E2.values()))


def _equivalent(a, b) -> bool:
    """Both directions proved; the iteration is monotone, so `a → b` is all that can fail."""
    return same(a, b) or implies(a, b)
