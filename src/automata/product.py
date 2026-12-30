"""Synchronous product of a future automaton with deterministic past monitors.

At each position the value of a past subformula is fixed by the prefix ending there, so
the monitors move first and the future automaton then reads the ordinary letter extended
with the resulting truth values:

    m_i' = delta_i(m_i, sigma)
    p_i  = m_i' is accepting
    q'   = delta_f(q, sigma + {p_i})

Because each `p_i` is a constant once the monitors' transitions are chosen, the future
guard is specialised by substitution and the product's guards mention only the ordinary
propositions. Determinism and completeness are inherited from the components, and states
are built from the initial one by reachability so the result stays small.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product as iproduct

from .symbolic_dfa import (
    FALSE,
    TRUE,
    GAnd,
    GFalse,
    GNot,
    GOr,
    GProp,
    GTrue,
    Guard,
    StateId,
    SymbolicDFA,
    SymbolicTransition,
    g_and,
    g_or,
)
from .validate import satisfiable

PastMonitor = tuple[str, SymbolicDFA]


def substitute_atoms(guard: Guard, assignment: dict[str, bool]) -> Guard:
    """Replace the named propositions by constants, leaving the rest alone."""
    if isinstance(guard, GProp):
        if guard.name in assignment:
            return TRUE if assignment[guard.name] else FALSE
        return guard
    if isinstance(guard, GNot):
        inner = substitute_atoms(guard.operand, assignment)
        if isinstance(inner, GTrue):
            return FALSE
        if isinstance(inner, GFalse):
            return TRUE
        return GNot(inner)
    if isinstance(guard, GAnd):
        parts = [substitute_atoms(o, assignment) for o in guard.operands]
        return g_and(*parts)
    if isinstance(guard, GOr):
        from .symbolic_dfa import g_or

        return g_or(*[substitute_atoms(o, assignment) for o in guard.operands])
    return guard


def compose_past(future: SymbolicDFA, monitors: Sequence[PastMonitor],
                 propositions: frozenset[str], *, prune: bool = True) -> SymbolicDFA:
    """Compose, keeping only reachable product states.

    `future` reads the ordinary propositions plus one atom per monitor; the result reads
    only `propositions`.
    """
    if not monitors:
        return future

    atom_names = [name for name, _ in monitors]
    automata = [dfa for _, dfa in monitors]

    start = (future.initial, *(dfa.initial for dfa in automata))
    numbering: dict[tuple[int, ...], StateId] = {start: 0}
    queue: list[tuple[int, ...]] = [start]
    transitions: list[SymbolicTransition] = []
    labels: list[tuple[StateId, str]] = []

    while queue:
        current = queue.pop(0)
        source = numbering[current]
        labels.append((source, "x".join(str(part) for part in current)))
        future_state, monitor_states = current[0], current[1:]

        monitor_moves = [automata[i].outgoing(state)
                         for i, state in enumerate(monitor_states)]
        for combination in iproduct(*monitor_moves):
            monitor_guard = g_and(*[move.guard for move in combination])
            if isinstance(monitor_guard, GFalse):
                continue
            assignment = {
                atom_names[i]: combination[i].target in automata[i].accepting
                for i in range(len(automata))
            }
            for move in future.outgoing(future_state):
                specialised = substitute_atoms(move.guard, assignment)
                guard = g_and(monitor_guard, specialised)
                if isinstance(guard, GFalse):
                    continue
                if prune and not satisfiable(guard):
                    continue
                successor = (move.target, *(m.target for m in combination))
                if successor not in numbering:
                    numbering[successor] = len(numbering)
                    queue.append(successor)
                transitions.append(
                    SymbolicTransition(source, guard, numbering[successor]))

    accepting = frozenset(index for state, index in numbering.items()
                          if state[0] in future.accepting)
    return SymbolicDFA(
        propositions=propositions,
        states=frozenset(numbering.values()),
        initial=0,
        accepting=accepting,
        transitions=tuple(transitions),
        labels=tuple(sorted(set(labels))),
    )


def letter_product(policy: SymbolicDFA, objective: SymbolicDFA,
                   letters: Sequence[frozenset[str]]
                   ) -> tuple[SymbolicDFA, dict[StateId, StateId],
                              dict[StateId, tuple[StateId, StateId]]]:
    """`objective_product` over an explicit alphabet (M13.6): each pair steps both automata
    on every letter by lookup — no guard conjunction, no solver.

    `letters` are the feasible letters over the union of both automata's propositions,
    `{End}` included. Each automaton reads its own projection of a letter (`SymbolicDFA.step`
    projects), so a letter the objective cannot tell from another still moves the policy
    correctly. The product carries the alphabet, and an edge's guard is the disjunction of
    the exact cubes of the letters taking it — data for rendering; the step relation reads
    the alphabet instead (M13.5). The third value maps each product state to its
    `(policy state, objective state)` pair.
    """
    propositions = policy.propositions | objective.propositions
    letters = tuple(dict.fromkeys(frozenset(s) for s in letters))
    stray = [s for s in letters if not s <= propositions]
    if stray:
        raise ValueError(f"letters outside the product's propositions: {stray[:3]}")
    names = sorted(propositions)
    cubes: dict[frozenset[str], Guard] = {}

    def cube(letter: frozenset[str]) -> Guard:
        if letter not in cubes:
            cubes[letter] = g_and(*(GProp(p) if p in letter else GNot(GProp(p))
                                    for p in names))
        return cubes[letter]

    entry_pairs = [(q, objective.initial) for q in sorted(policy.states)]
    numbering: dict[tuple[StateId, StateId], StateId] = {}
    queue: list[tuple[StateId, StateId]] = []
    for pair in entry_pairs:
        numbering[pair] = len(numbering)
        queue.append(pair)
    edges: dict[tuple[StateId, StateId], list[Guard]] = {}
    successors: dict[tuple[StateId, frozenset[str]], StateId] = {}
    while queue:
        current = queue.pop(0)
        q, m = current
        for letter in letters:
            q2, m2 = policy.step(q, letter), objective.step(m, letter)
            if q2 is None or m2 is None:
                raise ValueError(f"no transition from {current} on {sorted(letter)}")
            successor = (q2, m2)
            if successor not in numbering:
                numbering[successor] = len(numbering)
                queue.append(successor)
            edges.setdefault((numbering[current], numbering[successor]), []).append(
                cube(letter))
            successors[(numbering[current], letter)] = numbering[successor]

    accepting = frozenset(index for (q, m), index in numbering.items()
                          if q in policy.accepting and m in objective.accepting)
    labels = tuple(sorted((index, f"{policy.label_of(q)}x{objective.label_of(m)}")
                          for (q, m), index in numbering.items()))
    product = SymbolicDFA(
        propositions=propositions,
        states=frozenset(numbering.values()),
        initial=numbering[(policy.initial, objective.initial)],
        accepting=accepting,
        transitions=tuple(SymbolicTransition(s, g_or(*gs), t)
                          for (s, t), gs in sorted(edges.items())),
        labels=labels,
        alphabet=letters,
    )
    # The successor table is the one just computed: each edge's guard is the disjunction of
    # the exact cubes (over every proposition) of the letters taking it, so evaluating the
    # guards on a letter would find this same target. Handing it over saves that evaluation,
    # states x letters x guards, on every product.
    product.seed_successor_table(successors)
    entry = {q: numbering[pair] for q, pair in zip(sorted(policy.states), entry_pairs,
                                                   strict=True)}
    return product, entry, {index: pair for pair, index in numbering.items()}


def objective_product(policy: SymbolicDFA, objective: SymbolicDFA
                      ) -> tuple[SymbolicDFA, dict[StateId, StateId]]:
    """`A_Phi x A_obj` for objective queries (plan §7.1), and where each query enters it.

    Both automata read the same letters, `End` included, so a product state is accepting
    iff both components are, and `terminal_states()` of the product is exactly
    `Terminal_Phi(q) and Accept_obj(delta_obj(m, {End}))` with no special case.

    The objective restarts at *every* query, whatever policy state the slice is in, so the
    product is built from all of `(q, m0)`, not only from the policy's initial state. The
    returned map sends each policy state `q` to the product state `(q, m0)`.
    """
    entry_pairs = [(q, objective.initial) for q in sorted(policy.states)]
    numbering: dict[tuple[StateId, StateId], StateId] = {}
    queue: list[tuple[StateId, StateId]] = []
    for pair in entry_pairs:
        numbering[pair] = len(numbering)
        queue.append(pair)
    transitions: list[SymbolicTransition] = []
    while queue:
        current = queue.pop(0)
        q, m = current
        for left in policy.outgoing(q):
            for right in objective.outgoing(m):
                guard = g_and(left.guard, right.guard)
                if isinstance(guard, GFalse) or not satisfiable(guard):
                    continue
                successor = (left.target, right.target)
                if successor not in numbering:
                    numbering[successor] = len(numbering)
                    queue.append(successor)
                transitions.append(
                    SymbolicTransition(numbering[current], guard, numbering[successor]))

    accepting = frozenset(index for (q, m), index in numbering.items()
                          if q in policy.accepting and m in objective.accepting)
    labels = tuple(sorted((index, f"{policy.label_of(q)}x{objective.label_of(m)}")
                          for (q, m), index in numbering.items()))
    product = SymbolicDFA(
        propositions=policy.propositions | objective.propositions,
        states=frozenset(numbering.values()),
        initial=numbering[(policy.initial, objective.initial)],
        accepting=accepting,
        transitions=tuple(transitions),
        labels=labels,
    )
    return product, {q: numbering[pair] for q, pair in zip(sorted(policy.states),
                                                           entry_pairs, strict=True)}
