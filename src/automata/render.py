"""Printing automata for inspection.

Rendering is a debugging and explanation aid and never part of monitoring semantics: the
monitor reads `SymbolicDFA`, not this text. Guard operands are sorted so that the output is
stable between runs and can be diffed.

An automaton with an alphabet (M13) is only defined on its feasible letters, so its edges are
shown as the letters taking them — `{open}, {End}` — rather than as MONA's guards, which
also cover letters no event can carry and are long.
"""

from __future__ import annotations

from collections.abc import Iterable

from .symbolic_dfa import (
    GAnd,
    GFalse,
    GNot,
    GOr,
    GProp,
    GTrue,
    Guard,
    StateId,
    SymbolicDFA,
)


def format_guard(guard: Guard) -> str:
    """Render a guard, with operands in a stable order."""
    if isinstance(guard, GTrue):
        return "true"
    if isinstance(guard, GFalse):
        return "false"
    if isinstance(guard, GProp):
        return guard.name
    if isinstance(guard, GNot):
        inner = format_guard(guard.operand)
        return f"!{inner}" if isinstance(guard.operand, GProp) else f"!({inner})"
    if isinstance(guard, (GAnd, GOr)):
        joiner = " & " if isinstance(guard, GAnd) else " | "
        parts = sorted(format_guard(o) for o in guard.operands)
        rendered = joiner.join(
            f"({p})" if " | " in p and isinstance(guard, GAnd) else p for p in parts)
        return rendered
    raise AssertionError(f"unhandled guard {guard!r}")


def format_letter(letter: Iterable[str]) -> str:
    return "{" + ", ".join(sorted(letter)) + "}"


def edges(dfa: SymbolicDFA, state: StateId) -> list[tuple[str, StateId]]:
    """`(text, target)` per outgoing edge of `state`, sorted: the letters taking it when the
    automaton has an alphabet, its guard otherwise."""
    if dfa.alphabet is None:
        return sorted((format_guard(t.guard), t.target) for t in dfa.outgoing(state))
    by_target: dict[StateId, list[str]] = {}
    for letter in sorted(dfa.alphabet, key=lambda s: (len(s), sorted(s))):
        target = dfa.step(state, letter)
        if target is not None:
            by_target.setdefault(target, []).append(format_letter(letter))
    return sorted((", ".join(letters), target) for target, letters in by_target.items())


def reachable_states(dfa: SymbolicDFA) -> frozenset[StateId]:
    seen = {dfa.initial}
    queue = [dfa.initial]
    while queue:
        for transition in dfa.outgoing(queue.pop()):
            if transition.target not in seen:
                seen.add(transition.target)
                queue.append(transition.target)
    return frozenset(seen)


def state_flags(dfa: SymbolicDFA, state: StateId, *,
                terminal: frozenset[StateId] | None = None,
                reachable: frozenset[StateId] | None = None) -> tuple[str, ...]:
    flags: list[str] = []
    if state == dfa.initial:
        flags.append("initial")
    if state in dfa.accepting:
        flags.append("accepting")
    if terminal is not None and state in terminal:
        flags.append("terminal")
    if reachable is not None and state not in reachable:
        flags.append("unreachable")
    outgoing = dfa.outgoing(state)
    if outgoing and all(t.target == state for t in outgoing):
        flags.append("sink")
    return tuple(flags)


def format_automaton(dfa: SymbolicDFA, *, title: str | None = None,
                     fragment: str | None = None,
                     show_labels: bool = True) -> str:
    """A readable listing of every state and transition."""
    terminal = dfa.terminal_states()
    reachable = reachable_states(dfa)
    state_labels = dict(dfa.labels)

    lines: list[str] = []
    if title:
        lines.append(title)
    if fragment:
        lines.append(f"  fragment    {fragment}")
    lines.append(f"  alphabet    {', '.join(sorted(dfa.propositions))}")
    if dfa.alphabet is not None:
        lines.append(f"  letters     {len(dfa.alphabet)} feasible: "
                     + ", ".join(format_letter(s) for s in
                                 sorted(dfa.alphabet, key=lambda s: (len(s), sorted(s)))))
    lines.append(
        f"  states      {len(dfa.states)}"
        f"   initial {dfa.initial}"
        f"   accepting {{{', '.join(str(s) for s in sorted(dfa.accepting))}}}"
        f"   terminal {{{', '.join(str(s) for s in sorted(terminal))}}}"
    )
    lines.append(f"  transitions {len(dfa.transitions)}")
    lines.append("")

    for state in sorted(dfa.states):
        flags = state_flags(dfa, state, terminal=terminal, reachable=reachable)
        heading = f"  state {state}"
        if flags:
            heading += f"  [{', '.join(flags)}]"
        if show_labels and state in state_labels:
            heading += f"  ({state_labels[state]})"
        lines.append(heading)
        rendered = edges(dfa, state)
        if not rendered:
            lines.append("      (no outgoing transitions)")
            continue
        width = max(len(guard) for guard, _ in rendered)
        for guard, target in rendered:
            lines.append(f"      {guard.ljust(width)}  ->  {target}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def to_dot(dfa: SymbolicDFA, *, title: str | None = None,
           highlight: Iterable[StateId] = ()) -> str:
    """Graphviz source. Accepting states are double circles; `highlight` is filled."""
    marked = set(highlight)
    lines = ["digraph automaton {", "  rankdir = LR;"]
    if title:
        lines.append(f'  label = "{title}"; labelloc = t;')
    lines.append('  __init [shape = point];')
    for state in sorted(dfa.states):
        shape = "doublecircle" if state in dfa.accepting else "circle"
        style = ', style = filled, fillcolor = "#dddddd"' if state in marked else ""
        lines.append(f'  {state} [shape = {shape}{style}];')
    lines.append(f"  __init -> {dfa.initial};")
    for state in sorted(dfa.states):
        for text, target in edges(dfa, state):
            label = text.replace('"', '\\"')
            lines.append(f'  {state} -> {target} [label = "{label}"];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def _main(argv: list[str]) -> int:
    import argparse

    from ..parser.parse import parse
    from ..parser.typecheck import check
    from .compile import compile_policy

    parser = argparse.ArgumentParser(
        prog="python -m src.automata.render",
        description="Compile a policy and print its automaton.")
    parser.add_argument("policy", help="path to a .policy file")
    parser.add_argument("--dot", action="store_true", help="emit Graphviz instead")
    parser.add_argument("--no-validate", action="store_true",
                        help="skip conformance validation (faster on large alphabets)")
    args = parser.parse_args(argv)

    source = open(args.policy, encoding="utf-8").read()
    checked = check(parse(source, args.policy))
    compiled = compile_policy(checked, validate=not args.no_validate)

    if args.dot:
        print(to_dot(compiled.dfa, title=checked.name), end="")
    else:
        print(format_automaton(compiled.dfa, title=f"automaton for {checked.name}",
                               fragment=compiled.fragment.value), end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    raise SystemExit(_main(sys.argv[1:]))
