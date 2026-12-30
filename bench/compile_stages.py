"""M13.0: where compilation time goes, stage by stage.

    python -m bench.compile_stages [POLICY ...] [--cap SECONDS] [--k-max N]

With no POLICY, it runs the three `examples/agentC` policies. Each policy runs in a child
process that is killed after `--cap` seconds, and prints one line per finished stage, so a
policy that never finishes still shows which stage it was in:

* `parse`: parsing and type checking;
* `spot`: the future skeleton, or the whole formula for `FUTURE_ONLY`, through Spot;
* `mona-past`: each pure-past monitor through MONA (count, largest state count);
* `product`: `compose_past`, with its Z3 calls and a progress line every 10 s;
* `fol`: a `MIXED_NESTED` formula through the first-order route;
* `coreach`: the plain extendability table;
* `explain`: the `Eventually` / `WithinK` tables for every action, one line each.

The numbers compare builds of the same code on one machine; they are not absolute.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = [ROOT / "examples" / "agentC" / name
           for name in ("retail.policy", "airline.policy", "retail_strict.policy")]


def _say(*parts) -> None:
    print(*parts, flush=True)


def _stages(path: str, k_max: int) -> None:
    from src.automata import product as product_module
    from src.automata.fol_backend import FolBackend
    from src.automata.ltlf2dfa_backend import Ltlf2DfaBackend
    from src.automata.past_abstraction import abstract
    from src.automata.spot_backend import SpotBackend
    from src.automata.symbolic_dfa import END
    from src.explain.feedback import Explainer
    from src.offlineProcessor.channel import (
        action_letters_for,
        coreach_for,
        with_hidden_labels_for,
    )
    from src.parser.fragment import Fragment, classify
    from src.parser.parse import parse
    from src.parser.typecheck import check

    start = time.time()
    source = Path(path).read_text()
    checked = check(parse(source, path))
    props = checked.formula_propositions
    fragment = classify(checked.formula)
    _say(f"  parse       {time.time() - start:8.2f}s  {len(props)} labels, {fragment.name}")

    alphabet = props | {END}
    if fragment is Fragment.MIXED_NESTED:
        t = time.time()
        dfa = FolBackend().compile(checked.formula, alphabet)
        _say(f"  fol         {time.time() - t:8.2f}s  {len(dfa.states)} states")
    elif fragment is Fragment.FUTURE_ONLY:
        t = time.time()
        dfa = SpotBackend().compile(checked.formula, alphabet)
        _say(f"  spot        {time.time() - t:8.2f}s  {len(dfa.states)} states")
    else:
        abstraction = abstract(checked.formula, taken=alphabet)
        t = time.time()
        skeleton = SpotBackend().compile(abstraction.skeleton, alphabet | abstraction.atoms)
        _say(f"  spot        {time.time() - t:8.2f}s  skeleton {len(skeleton.states)} states, "
             f"{len(abstraction.parts)} past parts")
        t = time.time()
        past = Ltlf2DfaBackend(past=True)
        monitors = [(name, past.compile(part, alphabet)) for name, part in abstraction.parts]
        largest = max(len(m.states) for _, m in monitors)
        _say(f"  mona-past   {time.time() - t:8.2f}s  {len(monitors)} monitors, "
             f"largest {largest} states")

        calls = [0]
        original = product_module.satisfiable

        def counting(guard):
            calls[0] += 1
            return original(guard)

        product_module.satisfiable = counting
        t = time.time()
        stop = threading.Event()

        def progress():
            while not stop.wait(10):
                _say(f"    product  {time.time() - t:8.1f}s  {calls[0]} Z3 calls so far")

        threading.Thread(target=progress, daemon=True).start()
        dfa = product_module.compose_past(skeleton, monitors, alphabet)
        stop.set()
        _say(f"  product     {time.time() - t:8.2f}s  {len(dfa.states)} states, "
             f"{len(dfa.transitions)} edges, {calls[0]} Z3 calls")

    t = time.time()
    table = coreach_for(checked, dfa)
    _say(f"  coreach     {time.time() - t:8.2f}s")

    prepared = with_hidden_labels_for(checked)
    t = time.time()
    explainer = Explainer(prepared, dfa, table, k_max=k_max, letters=action_letters_for(prepared))
    _say(f"  letters     {time.time() - t:8.2f}s")
    for action in sorted(prepared.event_table):
        for k in (None, *range(1, k_max + 1)):
            t = time.time()
            explainer.objective_table(action, k)
            what = "Eventually" if k is None else f"WithinK {k}"
            _say(f"  explain     {time.time() - t:8.2f}s  {action} {what}")
    _say(f"  total       {time.time() - start:8.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("policies", nargs="*", type=Path)
    parser.add_argument("--cap", type=float, default=900.0)
    parser.add_argument("--k-max", type=int, default=3)
    args = parser.parse_args()
    ctx = mp.get_context("spawn")
    for path in args.policies or DEFAULT:
        _say(f"{path.relative_to(ROOT) if path.is_absolute() else path}")
        child = ctx.Process(target=_stages, args=(str(path), args.k_max))
        child.start()
        child.join(args.cap)
        if child.is_alive():
            child.kill()
            child.join()
            _say(f"  CAPPED after {args.cap:g}s")
        elif child.exitcode:
            _say(f"  FAILED (exit {child.exitcode})")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
