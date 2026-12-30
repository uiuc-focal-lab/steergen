"""Small random policies with list persistent variables, over finite sorts only (M14).

A separate generator, so the list-free generator's seeds — and every existing differential —
are untouched. Every sort is `Bool` or the three-member `Color`, so the explicit oracle can
enumerate every value and every list content, and stays exact.

Each policy has 1–2 lists of capacity 1–3, maybe one ordinary register, and 2–3 events
mixing `+L`, `↓`/`↑` ports, and `in`/`not in` conditions in `well_formed` and `when`.
Deterministic by seed.

With `reads=True` (F3) the conditions also read `len(L)`, `?L`, `last(L)` and `prev(L)`,
including reads that are undefined on a short list, alone and under `and`/`or`/`not`, so the
three-valued semantics is exercised. With `sets=True` every collection is declared `set`
(an append skips a value already held) and the conditions may read `len`/`?`, but not
`last`/`prev`, which a set does not have. The default stays as it was, so existing seeds give
the same policies.
"""

from __future__ import annotations

import random

LISTS = (("seen", "Color"), ("flags", "Bool"))
REGISTER = ("a", "Color")
LOCAL = ("c", "Color")

TEMPLATES = (
    "G({0} implies F {1})",
    "F {0}",
    "F({0} and X F {1})",
    "G({0} implies O {1})",
    "G(not {0}) or F {1}",
    "{0} U {1}",
    "G({0} implies not X F {1})",
)


def _reads(lists: dict[str, tuple[str, int]], has_local: bool,
           ordered: bool = True) -> list[str]:
    out = []
    for name, (sort, _) in lists.items():
        out += [f"len({name}) < 2", f"len({name}) == 1", f"?{name}", f"not ?{name}"]
        if not ordered:
            continue
        if sort == "Color":
            out += [f"last({name}) == R", f"prev({name}) != G", f"not (prev({name}) == B)",
                    f"len({name}) < 2 or prev({name}) == B",
                    f"last({name}) == R or prev({name}) == G",
                    f"last({name}) != B and len({name}) >= 1"]
            if has_local:
                out += [f"c == last({name})", f"c != prev({name}) or c == R"]
        else:
            out += [f"last({name})", f"not prev({name})", f"prev({name}) or last({name})"]
    return out


def _atom(rng: random.Random, lists: dict[str, tuple[str, int]], has_local: bool,
          register: str | None, reads: bool = False, sets: bool = False) -> str:
    options = ["true"]
    if reads:
        options += _reads(lists, has_local, not sets) * 2
    if has_local:
        options += ["c == R", "c != G"]
        options += [f"c in {name}" for name, (sort, _) in lists.items() if sort == "Color"]
        options += [f"c not in {name}" for name, (sort, _) in lists.items()
                    if sort == "Color"]
    for name, (sort, _) in lists.items():
        if sort == "Bool":
            options += [f"true in {name}", f"false not in {name}"]
    if register:
        options.append(f"{register} != B")
    return rng.choice(options)


def generate(seed: int, reads: bool = False, sets: bool = False) -> str:
    rng = random.Random(seed)
    chosen = rng.sample(LISTS, k=rng.choice((1, 1, 2)))
    lists = {name: (sort, rng.choice((1, 2, 2, 3))) for name, sort in chosen}
    register = REGISTER[0] if rng.random() < 0.4 else None
    events, labels = [], []
    for index in range(rng.choice((2, 3, 3))):
        name = f"E{index}"
        ports = [f"+{n}" for n in lists if rng.random() < 0.6]
        uses_register = register and rng.random() < 0.5
        if uses_register:
            ports.append(rng.choice(("↓", "↓", "↑")) + register)
        has_local = rng.random() < 0.7
        signature = ", ".join(ports)
        locals_text = f"local {LOCAL[0]} : {LOCAL[1]}" if has_local else ""
        visible = register if uses_register else None
        events.append(f"  event {name}[{signature}]({locals_text})\n"
                      f"    well_formed {_atom(rng, lists, has_local, visible, reads, sets)}")
        labels.append((f"L{index}", signature, name, "true"))
        if rng.random() < 0.7:
            labels.append((f"M{index}", signature, name,
                           _atom(rng, lists, has_local, visible, reads, sets)))
    picked = rng.sample(labels, k=2)
    atoms = [f"{n}[{sig}]" for n, sig, _, _ in picked]
    formula = rng.choice(TEMPLATES).format(*atoms)
    name = ("SetGen" if sets else "ListReads" if reads else "ListGen") + str(seed)
    lines = [f"policy {name} {{ id : String", "  sort Color = { R, G, B }"]
    if register:
        lines.append(f"  register {register} : {REGISTER[1]}")
    kind = "set" if sets else "list"
    lines += [f"  {kind} {n} : {s}[{k}]" for n, (s, k) in lists.items()]
    lines += events
    lines += [f"  eventLabel {n}[{sig}] matches {e} when {w}" for n, sig, e, w in labels]
    lines += [f"  formula {formula}", "}"]
    return "\n".join(lines)


def seeds(count: int = 30, every: int = 3):
    """Seeds for a differential: every `every`-th runs by default, the rest with --slow."""
    import pytest
    return [pytest.param(s, marks=() if s % every == 0 else pytest.mark.slow)
            for s in range(count)]
