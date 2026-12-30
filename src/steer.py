"""The easy way in: policy files (and, if needed, a mapper) in, a guard for tool calls out.

```python
from src import Steer

steer = Steer("policies/paper/equipment_booking.policy", k_max=3, workers=4)
print(steer.report())          # offline compilation: time per stage, or "from cache"

verdict = steer.check("placeOrder", {"id": "u1", "device": "X2", "price": 850,
                                     "kind": "Laptop", "kbd": 0, "mouse": 0})
if not verdict.allowed:
    print(verdict.feedback)    # what to tell the agent: why, and what would be accepted
steer.done()                   # may the sequences end? (refused, with what is owed, if not)
```

**Policies.** One path, a list of paths, or `{part: path}`. A part is one policy with its
own monitor; a list names each part by its file's stem.

**Compilation.** Each policy is compiled once and its artifact is cached under `cache_dir`,
keyed by the policy's text and the options that shape the artifact (`k_max`, `semantics`,
`explain`). Editing the policy recompiles it; anything else loads in well under a second.
`report()` shows, per part, whether it was compiled or loaded and how long each offline stage
took (a cached artifact keeps the timings of the run that compiled it).

**The mapper** turns a tool call into policy events. Leave it out when the tools *are* the
policy's events: a call to `placeOrder` is the event `placeOrder`, its arguments are the
event's fields by name, and the argument `id` names the sequence (`slice`). Otherwise give
a dict from tool name to an event name or a `Map`, e.g.

```python
mapper = {"order_device": Map("placeOrder", slice="user", fields={"price": "total"}),
          "search": None}                       # a tool no policy constrains
results = {"get_user": Map("userDetails", slice="user")}  # events read off a tool's output
```

or, for anything a table cannot say, an object with the `src.guard.Mapper` methods (as the
benchmark mappers in `benchmark/` are). Checking, committing and the feedback the agent
sees are `src.guard.PolicyGuard`'s, the same as in every benchmark.

`steer.tool(fn)` wraps a Python function as a guarded tool: the call is checked first, runs
only if allowed, and its result is observed.
"""

from __future__ import annotations

import datetime
import functools
import json
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import api
from .core.diagnostics import DiagnosticError
from .core.sorts import BOOL, INT, REAL, STRING
from .guard import DONE, Event, MappingError, PolicyGuard, ToolCall, Verdict
from .ingest import decode_event

__all__ = ["Steer", "Map", "Refused", "CompileInfo"]

#: The argument that names the sequence when the policy's id is plain (`id : S`).
SLICE_ARG = "id"
#: Bumped when the cache's file layout changes.
_CACHE_FORMAT = 1

Fields = Mapping[str, "str | Callable[[dict[str, Any]], Any]"]


# -- the mapper ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Map:
    """How one tool becomes one policy event.

    `event`: the event's name. `part`: the policy it belongs to; None means every policy
    that declares an event of that name (one call, several policies: all must accept).
    `slice`: the argument naming the sequence; a tuple of arguments for a tuple id; a
    function of the arguments; or None for the default (`id`, or the id's component names).
    `fields`: event field -> the tool argument it is read from, or a function of the
    arguments. A field not listed is read from the argument of the same name.
    `when`: only calls for which it holds are events; the others are not constrained.
    """

    event: str
    part: str | None = None
    slice: str | tuple[str, ...] | Callable[[dict[str, Any]], Any] | None = None
    fields: Fields = field(default_factory=dict)
    when: Callable[[dict[str, Any]], bool] | None = None


class _Undecodable(MappingError):
    """A call whose arguments do not fit the event (wrong sort, unknown enum member...)."""

    def __init__(self, tool: str, why: str) -> None:
        ValueError.__init__(self, f"`{tool}`: {why}")
        self.tool, self.argument, self.allowed = tool, "", None


class TableMapper:
    """`src.guard.Mapper` from a table of `Map`s (or the identity, with no table)."""

    def __init__(self, policies: Mapping[str, Any], calls: Mapping[str, Any] | None,
                 results: Mapping[str, Any] | None = None) -> None:
        self.policies = dict(policies)              # part -> PolicyView
        self.calls = None if calls is None else {
            tool: self._norm(m) for tool, m in calls.items()}
        self.result_maps = {tool: self._norm(m) for tool, m in (results or {}).items()}
        self.result_of = {m.event: tool for tool, m in self.result_maps.items()
                          if m is not None}
        self.sequence_tools: dict[str, str] = {}
        for tool, m in [*(self.calls or {}).items(), *self.result_maps.items()]:
            if m is not None and not self._parts(m):
                raise ValueError(f"{tool}: no policy declares an event {m.event!r}")

    @staticmethod
    def _norm(m: Any) -> Map | None:
        if m is None or isinstance(m, Map):
            return m
        if isinstance(m, str):
            return Map(m)
        raise TypeError(f"a mapper entry is an event name, a Map or None, not {m!r}")

    def _parts(self, m: Map) -> list[str]:
        if m.part is not None:
            if m.part not in self.policies:
                raise ValueError(f"no policy part {m.part!r} (parts: {sorted(self.policies)})")
            return [m.part] if m.event in self.policies[m.part].event_table else []
        return [p for p, view in self.policies.items() if m.event in view.event_table]

    def request(self, text: str) -> list[Event]:
        return []

    def call(self, name: str, args: dict[str, Any]) -> Event | list[Event] | None:
        if self.calls is None:                       # identity: the tool is the event
            m = Map(name) if any(name in v.event_table for v in self.policies.values()) \
                else None
        else:
            m = self.calls.get(name)
        if m is None or (m.when is not None and not m.when(args)):
            return None
        events = self._events(name, m, args)
        return events[0] if len(events) == 1 else events

    def results(self, name: str, args: dict[str, Any], output: Any) -> list[Event]:
        m = self.result_maps.get(name)
        values = {**args, **output} if isinstance(output, dict) else dict(args)
        if m is None or (m.when is not None and not m.when(values)):
            return []
        return self._events(name, m, values)

    def _events(self, tool: str, m: Map, args: dict[str, Any]) -> list[Event]:
        return [self._event(tool, part, m, args) for part in self._parts(m)]

    def _event(self, tool: str, part: str, m: Map, args: dict[str, Any]) -> Event:
        view = self.policies[part]
        schema = view.event_table[m.event]

        def read(name: str) -> Any:
            source = m.fields.get(name, name)
            if callable(source):
                return source(args)
            if source not in args:
                raise MappingError(tool, source)
            return args[source]

        payload = {port.register: read(port.register) for port in schema.signature.ports}
        local = {name: read(name) for name, _ in schema.locals}
        slice_id = self._slice(tool, view, m, args)
        envelope = {"id": list(slice_id) if isinstance(slice_id, tuple) else slice_id,
                    "action": m.event, "payload": payload, "locals": local}
        try:
            raw = decode_event(json.dumps(envelope, default=_json_value), view,
                               filename=f"<{tool}>", allow_repairs=False)
        except DiagnosticError as why:
            raise _Undecodable(tool, "; ".join(d.message for d in why.diagnostics)) from why
        return Event(part, raw.slice_id, raw.action, dict(raw.payload), dict(raw.locals))

    @staticmethod
    def _slice(tool: str, view: Any, m: Map, args: dict[str, Any]) -> Any:
        key = m.slice
        if callable(key):
            return key(args)
        if key is None:
            key = tuple(n for n, _ in view.slice_key.fields) if view.slice_key.is_tuple \
                else SLICE_ARG
        if isinstance(key, tuple):
            missing = [k for k in key if k not in args]
            if missing:
                raise MappingError(tool, missing[0])
            return tuple(args[k] for k in key)
        if key not in args:
            raise MappingError(tool, key)
        return args[key]


def _json_value(value: Any) -> Any:
    from decimal import Decimal
    if isinstance(value, Decimal):
        return float(value) if value != value.to_integral_value() else int(value)
    return str(value)


# -- compilation and its cache ---------------------------------------------------------------


@dataclass(frozen=True)
class CompileInfo:
    """How one part's artifact was obtained."""

    part: str
    policy: Path
    artifact: Path
    cached: bool
    #: Seconds per offline stage, from the run that compiled it (`artifact.build.STAGES`).
    stages: dict[str, float]
    compiled_at: str
    #: Seconds this process spent getting the artifact (compiling it, or loading it).
    seconds: float
    summary: dict[str, Any]

    @property
    def compile_seconds(self) -> float:
        return sum(self.stages.values())


def _cache_paths(cache_dir: Path, part: str, policy_hash: str, k_max: int, semantics: str,
                 explain: bool) -> tuple[Path, Path]:
    stem = f"{part}-{policy_hash[:12]}-k{k_max if explain else 0}-{semantics}"
    return cache_dir / f"{stem}.artifact.json", cache_dir / f"{stem}.compile.json"


def _obtain(part: str, policy: Path, *, cache_dir: Path | None, k_max: int, workers: int,
            semantics: str, explain: bool, rebuild: bool, verbose: bool):
    from .artifact.bundle import policy_hash

    source = policy.read_text()
    start = time.perf_counter()
    paths = None
    if cache_dir is not None:
        paths = _cache_paths(cache_dir, part, policy_hash(source), k_max, semantics, explain)
        if paths[0].is_file() and not rebuild:
            try:
                artifact = api.load_artifact(paths[0], source=source)
                meta = json.loads(paths[1].read_text()) if paths[1].is_file() else {}
                if meta.get("format", _CACHE_FORMAT) == _CACHE_FORMAT:
                    return artifact, CompileInfo(
                        part, policy, paths[0], True, meta.get("stages", {}),
                        meta.get("compiled_at", "?"), time.perf_counter() - start,
                        artifact.summary())
            except Exception:                        # stale or unreadable: compile again
                pass
    if verbose:
        print(f"[steergen] compiling {part} ({policy}) ...", flush=True)
    stages: dict[str, float] = {}
    artifact = api.compile_policy(source, filename=str(policy), k_max=k_max, workers=workers,
                                  explain=explain, semantics=semantics, timings=stages)
    when = datetime.datetime.now().isoformat(timespec="seconds")
    target = Path("<memory>")
    if paths is not None:
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        api.save_artifact(artifact, paths[0])
        paths[1].write_text(json.dumps({"format": _CACHE_FORMAT, "policy": str(policy),
                                        "compiled_at": when, "k_max": k_max,
                                        "workers": workers, "semantics": semantics,
                                        "stages": stages}, indent=2))
        target = paths[0]
    info = CompileInfo(part, policy, target, False, stages, when,
                       time.perf_counter() - start, artifact.summary())
    if verbose:
        print(f"[steergen] {part}: compiled in {info.compile_seconds:.1f} s", flush=True)
    return artifact, info


def _parts(policies: str | Path | Iterable[str | Path] | Mapping[str, str | Path]
           ) -> dict[str, Path]:
    if isinstance(policies, (str, Path)):
        policies = [policies]
    if isinstance(policies, Mapping):
        parts = {str(k): Path(v) for k, v in policies.items()}
    else:
        parts = {}
        for p in map(Path, policies):
            if p.stem in parts:
                raise ValueError(f"two policies are named {p.stem!r}: pass {{part: path}}")
            parts[p.stem] = p
    for part, path in parts.items():
        if not path.is_file():
            raise FileNotFoundError(f"policy {part!r}: no file {path}")
    return parts


# -- the guard -------------------------------------------------------------------------------


class Refused(Exception):
    """A guarded tool (`Steer.tool`) whose call the policy refused. `feedback` is what to
    tell the agent."""

    def __init__(self, tool: str, verdict: Verdict) -> None:
        super().__init__(f"{tool} refused by policy:\n{verdict.feedback}")
        self.tool, self.verdict, self.feedback = tool, verdict, verdict.feedback


class Steer:
    """Policies in front of tool calls. See the module docstring."""

    def __init__(self, policies: str | Path | Iterable[str | Path] | Mapping[str, str | Path],
                 mapper: Mapping[str, Any] | Any | None = None, *,
                 results: Mapping[str, Any] | None = None,
                 k_max: int = 3, workers: int = 1, explain: bool = True,
                 semantics: str = "coop", cache_dir: str | Path | None = "out/steer",
                 rebuild: bool = False, verbose: bool = True, enforce: bool = True,
                 **monitor_options: Any) -> None:
        self.parts = _parts(policies)
        self.artifacts: dict[str, Any] = {}
        self.compiled: dict[str, CompileInfo] = {}
        cache = None if cache_dir is None else Path(cache_dir)
        for part, path in self.parts.items():
            self.artifacts[part], self.compiled[part] = _obtain(
                part, path, cache_dir=cache, k_max=k_max, workers=workers,
                semantics=semantics, explain=explain, rebuild=rebuild, verbose=verbose)
        self.explain, self.enforce = explain, enforce
        self.monitor_options = monitor_options
        views = {part: a.policy for part, a in self.artifacts.items()}
        if mapper is None or isinstance(mapper, Mapping):
            self.mapper = TableMapper(views, mapper, results)
        else:
            if results is not None:
                raise ValueError("`results` goes with a table mapper; a Mapper object "
                                 "reads results itself")
            self.mapper = mapper
        self.check_seconds: list[float] = []
        self.reset()

    # -- episodes ------------------------------------------------------------------------

    def reset(self, user_message: str | None = None) -> None:
        """Start over: fresh monitors (no sequence open), the compiled artifacts kept."""
        monitors = {part: api.open_monitor(a,
                                           **self.monitor_options)
                    for part, a in self.artifacts.items()}
        self.guard = PolicyGuard(monitors, self.mapper, enforce=self.enforce,
                                 user_message=user_message)

    @property
    def log(self) -> list[dict[str, Any]]:
        """Every check, result and end so far, with the events and any feedback."""
        return self.guard.log

    # -- calls ---------------------------------------------------------------------------

    def check(self, tool: str, args: Mapping[str, Any] | None = None) -> Verdict:
        """Check a call before it runs; an allowed call is committed. `verdict.feedback` is
        what to tell the agent when it is refused."""
        start = time.perf_counter()
        try:
            return self.guard.check(ToolCall(tool, dict(args or {})))
        finally:
            self.check_seconds.append(time.perf_counter() - start)

    def observe(self, tool: str, args: Mapping[str, Any] | None, output: Any, *,
                is_error: bool = False) -> None:
        """A call that ran, with its output: the result events (`results`) are committed."""
        text = output if isinstance(output, str) else json.dumps(output, default=_json_value)
        self.guard.observe(ToolCall(tool, dict(args or {})), text, is_error)

    def would_allow(self, tool: str, args: Mapping[str, Any] | None = None) -> bool:
        """Whether the call would be allowed now, without committing it."""
        try:
            event = self.mapper.call(tool, dict(args or {}))
        except (KeyError, ValueError, TypeError):    # MappingError is a ValueError
            return False
        events = [] if event is None else event if isinstance(event, list) else [event]
        return all(api.would_accept(self.guard.monitors[e.part], e.raw()).accepted
                   for e in events)

    def done(self) -> Verdict:
        """The agent says it is finished: allowed only when every open sequence may end
        (then they are ended); otherwise the feedback says what each still owes."""
        return self.check(DONE)

    def tool(self, fn: Callable | None = None, *, name: str | None = None):
        """Decorate a function as a guarded tool: checked before it runs (raising `Refused`
        when the policy refuses it), observed after."""
        def wrap(f: Callable) -> Callable:
            tool_name = name or f.__name__

            @functools.wraps(f)
            def guarded(**kwargs: Any) -> Any:
                verdict = self.check(tool_name, kwargs)
                if not verdict.allowed:
                    raise Refused(tool_name, verdict)
                try:
                    out = f(**kwargs)
                except Exception:
                    self.observe(tool_name, kwargs, "", is_error=True)
                    raise
                self.observe(tool_name, kwargs, out)
                return out
            return guarded
        return wrap(fn) if fn is not None else wrap

    # -- for the agent -------------------------------------------------------------------

    def tool_schemas(self) -> list[dict[str, Any]]:
        """A JSON-schema tool definition per event the agent can call (not the result
        events), for the identity mapper: the sequence argument, then the event's fields."""
        out, seen = [], set()
        for view in (a.policy for a in self.artifacts.values()):
            for name, schema in view.event_table.items():
                if name in seen or name in getattr(self.mapper, "result_of", {}) \
                        or name in view.environment_events:
                    continue
                seen.add(name)
                props: dict[str, Any] = {}
                if view.slice_key.is_tuple:
                    for n, sort in view.slice_key.fields:
                        props[n] = _schema_of(sort)
                else:
                    props[SLICE_ARG] = {**_schema_of(view.slice_key.fields[0][1]),
                                        "description": "the sequence (case) this call is in"}
                for port in schema.signature.ports:
                    props[port.register] = _schema_of(view.port_sorts[port.register])
                for n, sort in schema.locals:
                    props[n] = _schema_of(sort)
                out.append({"name": name, "input_schema": {
                    "type": "object", "properties": props, "required": list(props)}})
        return out

    # -- the report ----------------------------------------------------------------------

    def report(self) -> str:
        """Offline: per part, compiled or cached, and the time of each stage. Online: the
        checks so far and their time."""
        lines = ["steergen — offline compilation"]
        for info in self.compiled.values():
            s = info.summary
            how = (f"loaded from cache in {info.seconds:.2f} s "
                   f"(compiled {info.compiled_at}, took {info.compile_seconds:.1f} s)"
                   if info.cached else f"compiled in {info.compile_seconds:.1f} s")
            ex = s.get("explanations") or {}
            lines.append(f"  {info.part}  [{s['policy']}]  {how}")
            lines.append(f"      {s['states']} automaton states · {len(s['actions'])} events · "
                         f"{s['registers']} registers · "
                         + (f"{ex.get('tables', 0)} explanation tables (k_max={ex['k_max']})"
                            if ex else "no explanation tables"))
            if info.stages:
                lines.append("      " + " · ".join(f"{k} {v:.2f} s"
                                                    for k, v in info.stages.items()))
            lines.append(f"      artifact: {info.artifact}")
        total = sum(i.compile_seconds for i in self.compiled.values())
        lines.append(f"  total compile time: {total:.1f} s")
        if self.check_seconds:
            n = len(self.check_seconds)
            mean = 1000 * sum(self.check_seconds) / n
            worst = 1000 * max(self.check_seconds)
            lines.append(f"online: {n} check(s), mean {mean:.1f} ms, max {worst:.1f} ms")
        return "\n".join(lines)

    def timings(self) -> dict[str, Any]:
        """`report()` as data."""
        return {part: {"cached": i.cached, "compile_seconds": round(i.compile_seconds, 3),
                       "stages": {k: round(v, 3) for k, v in i.stages.items()},
                       "obtained_in_seconds": round(i.seconds, 3),
                       "compiled_at": i.compiled_at, "artifact": str(i.artifact)}
                for part, i in self.compiled.items()}

    def __repr__(self) -> str:
        return f"Steer({', '.join(self.parts)})"


def _schema_of(sort: Any) -> dict[str, Any]:
    if sort.members:
        return {"type": "string", "enum": list(sort.members)}
    return {BOOL.name: {"type": "boolean"}, INT.name: {"type": "integer"},
            REAL.name: {"type": "number"}, STRING.name: {"type": "string"}
            }.get(sort.name, {"type": "string"})
