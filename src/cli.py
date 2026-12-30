"""`python -m src <command>` — the command line over `src.api`.

    compile POLICY [-o OUT] [--objective ID]... [--k-max N] [--no-explain] [--arm ARM]
            [--semantics coop|game]
    info    ARTIFACT
    task    ARTIFACT [--action A]... [--no-schema]
    check   ARTIFACT [REPLY] [--history TRACE] [--require ID] [--json] [--no-explain]
            [--strategies [--strategy-depth N] [--strategy-bindings]]
    explain ARTIFACT [REPLY] [--history TRACE] [--json] [--strategies [--strategy-depth N] [--strategy-bindings]]
    guide   ARTIFACT --slice ID [--action A] [--history TRACE] [--json]
    replay  ARTIFACT TRACE [--keep-going] [--end] [--json]
    graph   ARTIFACT|POLICY [--dot]

`compile` is the only command that needs the compiler (and `graph` on a policy file); the
others load the artifact and run on what it stores. REPLY is a file, `-` for standard input
(the default), or the JSON text itself. A TRACE is one JSON event, a JSON array of them, or
one per line; `--history` replays it before the reply is checked. An artifact compiled with
`--arm` is read by the commands that open a monitor only with the same `--arm`.

Exit status: 0 accepted (or nothing to decide), 1 rejected, 2 an error (unreadable input, a
bad artifact), 3 the solver gave up.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core.diagnostics import DiagnosticError

OK, REJECTED, ERROR, UNKNOWN = 0, 1, 2, 3
#: `artifact.bundle.ARMS`, spelled out: that module loads Z3, which `--help` should not need.
ARMS = ("qe", "noqe", "closed")


def _read(argument: str | None) -> str:
    if argument is None or argument == "-":
        return sys.stdin.read()
    if argument.lstrip().startswith(("{", "[")):
        return argument
    return Path(argument).read_text()


def _print_json(data) -> None:
    print(json.dumps(data, indent=1, default=str, ensure_ascii=False))


def _status(result) -> int:
    from .onlineProcessor.result import Decision
    if result.accepted:
        return OK
    return UNKNOWN if result.decision == Decision.UNKNOWN_SOLVER else REJECTED


def _session(args, *, explain=None):
    from .api import Session
    source = Path(args.source).read_text() if getattr(args, "source", None) else None
    session = Session.open(args.artifact, source=source, explain=explain,
                           timeout_ms=args.timeout_ms, arm=args.arm,
                           strategies=getattr(args, "strategies", False),
                           strategy_depth=getattr(args, "strategy_depth", None),
                           strategy_bindings=getattr(args, "strategy_bindings", False))
    history = getattr(args, "history", None)
    if history:
        events = session.read_events(Path(history).read_text(), filename=history)
        for number, result in enumerate(session.replay(events), 1):
            if not result.accepted:
                raise ValueError(f"{history}: history event {number} was rejected:\n"
                                 + result.render())
    return session


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return ERROR


# --- commands ---------------------------------------------------------------------------------


def cmd_compile(args) -> int:
    from .api import compile_file, save_artifact
    timings: dict[str, float] = {}
    artifact = compile_file(args.policy, objectives=tuple(args.objective),
                            explain=not args.no_explain, k_max=args.k_max, arm=args.arm,
                            semantics=args.semantics, timings=timings)
    out = args.output or str(Path(args.policy).with_suffix(".artifact.json"))
    save_artifact(artifact, out)
    print(f"wrote {out}")
    _print_json({**artifact.summary(), "compile_seconds": {
        "total": round(sum(timings.values()), 3),
        **{stage: round(t, 3) for stage, t in timings.items()}}})
    return OK


def cmd_info(args) -> int:
    from .artifact import load
    artifact = load(args.artifact)
    _print_json({**artifact.summary(), "formula": artifact.policy.formula_text,
                 "labels": sorted(artifact.policy.propositions),
                 "formula_labels": sorted(artifact.policy.formula_propositions)})
    return OK


def cmd_task(args) -> int:
    from .artifact import load
    actions = tuple(args.action) or None
    print(load(args.artifact).task_block(actions, include_schema=not args.no_schema), end="")
    return OK


def cmd_check(args, *, commit: bool = True) -> int:
    from .api import render, result_to_dict
    session = _session(args, explain=False if args.no_explain else None)
    reply = _read(args.reply)
    if commit:
        result = session.check(reply, require=args.require)
    else:
        result = session.explain(reply, require=args.require).result
    if args.json:
        _print_json(result_to_dict(result))
    else:
        print(render(result))
    return _status(result)


def cmd_explain(args) -> int:
    args.no_explain = False
    return cmd_check(args, commit=False)


def cmd_guide(args) -> int:
    from .api import to_data, to_text
    session = _session(args, explain=True)
    value = (session.outlook(args.slice, args.action) if args.action
             else session.guidance(args.slice))
    if value is None:
        print("the solver could not decide this within its budget", file=sys.stderr)
        return UNKNOWN
    if args.json:
        _print_json(to_data(value))
    else:
        print(to_text(value))
    return OK


def cmd_replay(args) -> int:
    from .api import render, result_to_dict
    session = _session(args, explain=None)
    events = session.read_events(Path(args.trace).read_text(), filename=args.trace)
    results = session.replay(events, stop_on_reject=not args.keep_going)
    status = OK
    rows = []
    for number, (event, result) in enumerate(zip(events, results, strict=False), 1):
        rows.append({"event": number, "id": event.slice_id, "action": event.action,
                     **result_to_dict(result)})
        if not args.json:
            print(f"[{number}] {event.slice_id} {event.action}: {render(result)}")
        if not result.accepted:
            status = max(status, _status(result))
    if args.end and (status == OK or args.keep_going):
        result = session.end()
        rows.append({"event": "End", **result_to_dict(result)})
        if not args.json:
            print(f"[End] {render(result)}")
        status = max(status, _status(result))
    if args.json:
        _print_json(rows)
    return status


def cmd_graph(args) -> int:
    from .automata.render import format_automaton, to_dot
    path = Path(args.target)
    if path.suffix == ".json":
        from .artifact import load
        artifact = load(path)
        dfa, title = artifact.dfa, artifact.policy.name
    else:
        from .automata.compile import compile_policy
        from .parser.parse import parse
        from .parser.typecheck import check
        policy = check(parse(path.read_text(), str(path)))
        dfa, title = compile_policy(policy).dfa, policy.name
    print(to_dot(dfa, title=title) if args.dot else format_automaton(dfa, title=title))
    return OK


# --- the parser -----------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="python -m src",
                                  description="Compile, check and explain steergen policies.")
    sub = top.add_subparsers(dest="command", required=True)

    def online(name: str, help: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help)
        p.add_argument("artifact", help="an artifact written by `compile`")
        p.add_argument("--source", help="the policy source the artifact must match")
        p.add_argument("--timeout-ms", type=int, default=5000,
                       help="per solver call (default 5000)")
        p.add_argument("--arm", choices=ARMS, default="qe",
                       help="the arm the artifact was compiled for; outside the default, Z3 "
                            "answers its queries")
        return p

    p = sub.add_parser("compile", help="compile a policy into an artifact")
    p.add_argument("policy")
    p.add_argument("-o", "--output", help="default: POLICY with suffix .artifact.json")
    p.add_argument("--objective", action="append", default=[],
                   help="register an objective, e.g. 'Eventually(Confirmed)' or "
                        "'WithinK(Confirmed, 3)'; repeatable")
    p.add_argument("--k-max", type=int, default=5,
                   help="explanations look this many events ahead (default 5)")
    p.add_argument("--no-explain", action="store_true",
                   help="leave out the explanation tables (smaller, faster to build)")
    p.add_argument("--arm", choices=ARMS, default="qe",
                   help="closed or noqe keep the extendability table's quantifiers, to "
                        "measure what eliminating them saves online; needs --no-explain")
    p.add_argument("--semantics", choices=("coop", "game"), default="coop",
                   help="coop (default): environment events (tool results, user facts) are "
                        "chosen cooperatively, as in the paper. game: they are chosen by an "
                        "adversary (needs `response` lines); every objective and "
                        "explanation table is then a game table, and the cooperative plain "
                        "table is kept as the guard's fallback")
    p.set_defaults(run=cmd_compile)

    p = sub.add_parser("info", help="summarise an artifact")
    p.add_argument("artifact")
    p.set_defaults(run=cmd_info)

    p = sub.add_parser("task", help="print the policy and event contract for a prompt")
    p.add_argument("artifact")
    p.add_argument("--action", action="append", default=[])
    p.add_argument("--no-schema", action="store_true")
    p.set_defaults(run=cmd_task)

    for name, run, help in (("check", cmd_check, "decide one model reply"),
                            ("explain", cmd_explain,
                             "decide one reply without committing, and explain it")):
        p = online(name, help)
        p.add_argument("reply", nargs="?", help="file, '-' for stdin, or JSON text")
        p.add_argument("--history", help="a trace to replay first")
        p.add_argument("--require", help="an objective registered at compile time")
        p.add_argument("--json", action="store_true")
        if name == "check":
            p.add_argument("--no-explain", action="store_true")
        p.add_argument("--strategies", action="store_true",
                       help="game artifacts: explain a refused call as a game (the answer "
                            "that spoils it, the plan that gets it accepted whatever the "
                            "tools return)")
        p.add_argument("--strategy-depth", type=int, default=None,
                       help="cut the plan after N calls (1: the first move only)")
        p.add_argument("--strategy-bindings", action="store_true",
                       help="with --strategies: say what each call and answer binds")
        p.set_defaults(run=run)

    p = online("guide", "what a slice may do next, or how soon an action can happen")
    p.add_argument("--slice", required=True)
    p.add_argument("--action", help="ask how soon this action can happen")
    p.add_argument("--history", help="a trace to replay first")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_guide)

    p = online("replay", "check a whole trace")
    p.add_argument("trace")
    p.add_argument("--keep-going", action="store_true", help="continue after a rejection")
    p.add_argument("--end", action="store_true", help="then end the run (global End)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_replay)

    p = sub.add_parser("graph", help="print the policy automaton")
    p.add_argument("target", help="an artifact (.json) or a policy file")
    p.add_argument("--dot", action="store_true", help="Graphviz instead of text")
    p.set_defaults(run=cmd_graph)
    return top


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except DiagnosticError as exc:
        return _fail(str(exc))
    except (OSError, ValueError, KeyError) as exc:
        return _fail(f"error: {exc}")


if __name__ == "__main__":
    sys.exit(main())
