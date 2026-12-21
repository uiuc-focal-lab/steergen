"""Small random policies over *finite* sorts, for exhaustive differential testing.

Every sort is `Bool` or a three-member enum, so the explicit oracle can enumerate every
value and is exact. That is what lets one generated policy check M6, M7 and M8 against each
other at every configuration, rather than trusting a sampled domain.

Conditions may also read `id`. It is a String, but it is fixed per slice and never
enumerated, so the explicit oracle stays exact; `SLICE_IDS` are the ids a differential
should range over, chosen so that every generated `id` condition is true for one and false
for another.

Deterministic by seed, so a failing seed is a reproducible bug report.
"""

from __future__ import annotations

import random

REGISTERS = (("a", "Color"), ("b", "Bool"))
SLICE_IDS = ("s", "t")
ID_ATOMS = ('id == "s"', 'id != "s"', 'id in ["s", "u"]')
LOCALS = (("c", "Color"), ("d", "Bool"))

FUTURE_TEMPLATES = (
    "G({0} implies F {1})",
    "F {0}",
    "{0} U {1}",
    "G({0} implies X {1})",
    "G(not {0}) or F {1}",
    "F({0} and X F {1})",
    "G({0} implies not F {1})",
)
PAST_TEMPLATES = (
    "G({0} implies O {1})",
    "G({1} implies Y {0})",
)


def _atoms(rng: random.Random, registers: dict[str, str], ports: dict[str, str],
           local: tuple[str, str] | None) -> str:
    """One well-formedness or label condition over what this declaration can see."""
    options = ["true", *ID_ATOMS]
    for name in ports:
        if registers[name] == "Color":
            options += [f"{name} != R", f"{name} in [R, G]"]
        else:
            options += [name, f"not {name}"]
        if local is not None and local[1] == registers[name]:
            options.append(f"{local[0]} == {name}")
            options.append(f"{local[0]} != {name}")
    if local is not None:
        options += ([f"{local[0]} in [G, B]"] if local[1] == "Color" else [local[0]])
    picked = rng.sample(options, k=min(len(options), rng.choice((1, 1, 2))))
    return " and ".join(picked)


def generate(seed: int, *, past: bool = True) -> str:
    rng = random.Random(seed)
    registers = dict(rng.sample(REGISTERS, k=rng.choice((1, 2))))
    events = []
    labels = []
    for index in range(rng.choice((2, 2, 3))):
        name = f"E{index}"
        ports = {r: rng.choice(("↓", "↓", "↑")) for r in registers if rng.random() < 0.7}
        local = rng.choice((None, *LOCALS))
        signature = ", ".join(f"{m}{r}" for r, m in ports.items())
        locals_text = f"local {local[0]} : {local[1]}" if local else ""
        events.append(f"  event {name}[{signature}]({locals_text})\n"
                      f"    well_formed {_atoms(rng, registers, ports, local)}")
        labels.append((f"L{index}", signature, name, "true"))
        if rng.random() < 0.5:
            labels.append((f"M{index}", signature, name,
                           _atoms(rng, registers, ports, local)))

    chosen = rng.sample(labels, k=2)
    atoms = [f"{n}[{sig}]" for n, sig, _, _ in chosen]
    templates = FUTURE_TEMPLATES + (PAST_TEMPLATES if past else ())
    formula = rng.choice(templates).format(*atoms)

    lines = [f"policy Gen{seed} {{ id : String", "  sort Color = { R, G, B }"]
    lines += [f"  register {r} : {s}" for r, s in registers.items()]
    lines += events
    lines += [f"  eventLabel {n}[{sig}] matches {e} when {w}" for n, sig, e, w in labels]
    lines += [f"  formula {formula}", "}"]
    return "\n".join(lines)


def seeds(count: int = 30, every: int = 3):
    """Seeds for a differential: every `every`-th runs by default, the rest only with --slow."""
    import pytest
    return [pytest.param(s, marks=() if s % every == 0 else pytest.mark.slow)
            for s in range(count)]
