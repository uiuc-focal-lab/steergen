"""A tool-using agent behind steergen monitors: the part that does not depend on a benchmark.

A benchmark supplies exactly two things:

- the **policies**, one per *part* (compiled artifacts, opened with `load_monitors`);
- a **mapper** (`Mapper`): the user's request, each tool call and each tool result, as
  events of those policies. It decides which sequence (slice) an event belongs to. It
  never sees a monitor.

`PolicyGuard` does the rest, the same way for every benchmark:

- `start(text)` takes the user's request: the mapper's request events are fed as the
  first events of every sequence of their part, when the sequence opens;
- `check(call)`: a call is checked before it runs. A call mapped to several events (several
  policies) is accepted only if every one is, and only then are they committed;
- `observe(call, output)`: the result events of a call that ran are committed;
- `done` is accepted only when every open sequence may end, and then ends them all.

What the agent is told is the monitor's own output only: `api.render` of a refusal and, at
`done`, `api.guidance` for each sequence that may not end. A call refused because its
`well_formed` is false (S3b) also gets the event's declaration as the policy source writes it
(`event_declarations`): its fields, the condition, and the comments that say what each field
is and where its value comes from. Sections a guard is built to `omit` (by heading) are left
out. The one rewriting is generic:
an event the harness emits from a tool's result (`Mapper.result_of`) is named by that tool,
since the agent cannot call it, and is dropped from the lists of actions to take next. A
call the mapper cannot place in a sequence (a missing or malformed argument) is refused
with a fixed message naming the tool and the argument. No other text reaches the agent.

Some calls do not say which sequence they are about (`Mapper.sequence_tools`, e.g. a
compliance flag that names no route). Such a call is given an optional `sequence_id`
argument (added to its schema by `tools`, removed before it runs by `tool_args`). When it
names none and several sequences of its part are open, the guard does not guess: the call
is refused with the open sequences listed (those that still owe an action marked), and the
agent is asked to call again naming one. A refused `done` likewise names the argument for
every sequence that still owes an action.

With `explain=False` (an ablation) the agent is told only that a call was refused, or at
`done` that the task is not finished; the monitors' full output is still kept in the log. A
call that does not say which sequence it is about is the one exception: how to name one is
the interface (the open sequences and the argument to pass), told in both arms; which of them
still owes an action is the monitor's, and is not.
"""

from __future__ import annotations

import json
import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from . import api
from .core.events import END_ACTION, RawEvent, SliceId
from .onlineProcessor.result import Decision

# -- the agent side ------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    name: str
    input: dict[str, Any]
    id: str = ""


@dataclass
class Verdict:
    allowed: bool
    feedback: str = ""                    # shown to the agent when refused
    data: dict[str, Any] = field(default_factory=dict)


ALLOW = Verdict(True)

#: The call by which the agent says it has finished.
DONE = "done"
#: How the log names the end of a turn without a tool call (`end_turn`).
END_OF_TURN = "(end of turn)"

#: The argument by which the agent names the sequence of a call whose own arguments do not
#: (`Mapper.sequence_tools`).
SEQUENCE_ARG = "sequence_id"


# -- the mapper ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """One event for one part's monitor: (part, slice id, action, payload, locals)."""
    part: str
    slice_id: SliceId
    action: str
    payload: dict[str, Any]
    locals: dict[str, Any]

    def raw(self) -> RawEvent:
        return RawEvent(self.slice_id, self.action, self.payload, self.locals)

    def record(self) -> dict[str, Any]:
        """The event as the policy sees it, for logs and stored traces."""
        return {"part": self.part, "action": self.action, "payload": dict(self.payload),
                "locals": dict(self.locals)}

    def into(self, slice_id: SliceId) -> Event:
        return Event(self.part, slice_id, self.action, self.payload, self.locals)


class MappingError(ValueError):
    """A call the mapper cannot place in a sequence: a required argument is missing or
    malformed. The agent is told only the tool, the argument and, when the tool's own schema
    declares them, the values it accepts (`allowed`)."""

    def __init__(self, tool: str, argument: str,
                 allowed: tuple[str, ...] | None = None) -> None:
        values = f" (one of: {', '.join(repr(v) for v in allowed)})" if allowed else ""
        super().__init__(f"`{tool}` needs a valid argument '{argument}'{values} to be "
                         "checked against the policy")
        self.tool, self.argument, self.allowed = tool, argument, allowed


class Mapper(Protocol):
    #: Result events (emitted from tool results, never proposed by the agent) -> the tool
    #: whose result they report.
    result_of: Mapping[str, str]
    #: Optional. Tools whose arguments do not name their sequence -> their part: when
    #: several sequences of that part are open, the agent must name one (`SEQUENCE_ARG`).
    sequence_tools: Mapping[str, str]

    def request(self, text: str) -> list[Event]:
        """The user's request as events, one per part whose policy reads it. Their
        `slice_id` is ignored: each is fed first in every sequence of its part."""

    def call(self, name: str, args: dict[str, Any]) -> Event | list[Event] | None:
        """The event(s) of a call, or None for a call no policy constrains. Raises
        `MappingError` (or `KeyError` for a missing argument) for one it cannot place."""

    def results(self, name: str, args: dict[str, Any], output: Any) -> list[Event]:
        """The result events of a call that ran, from its (JSON-decoded) output."""


# -- the monitors --------------------------------------------------------------------------


def load_monitors(policies: Mapping[str, Path], artifacts: Mapping[str, Path], *,
                  k_max: Mapping[str, int], explain: Mapping[str, bool] | None = None,
                  workers: int = 1, rebuild: bool = False,
                  explain_paths: int = 5, semantics: str = "coop",
                  strategies: bool = False,
                  strategy_bindings: bool = False) -> dict[str, Any]:
    """One monitor per part, from its saved artifact when that matches the policy source
    and the explanation depth, compiling (and saving) it otherwise. `explain_paths` caps the
    accepted paths a refusal lists (all of minimal length, up to the cap). `strategies`
    (F6, off by default; game semantics only) explains refusals as games;
    `strategy_bindings` adds what each step of the plan binds."""
    from .artifact.bundle import save

    if strategies and semantics != "game":
        raise ValueError("strategies explain game artifacts: pass semantics='game'")
    monitors = {}
    for part, policy in policies.items():
        source = Path(policy).read_text()
        path = Path(artifacts[part])
        explains = True if explain is None else explain.get(part, True)
        wanted = k_max[part] if explains else None
        artifact = None
        if path.is_file() and not rebuild:
            try:
                artifact = api.load_artifact(path, source=source)
            except Exception:            # stale or unreadable: rebuild
                artifact = None
            stored = getattr(getattr(artifact, "explanations", None), "k_max", None)
            if artifact is not None and stored != wanted:
                artifact = None          # built for another explanation depth
            if artifact is not None and artifact.semantics != semantics:
                artifact = None          # F6: built cooperatively, or as a game
        if artifact is None:
            artifact = api.compile_policy(source, filename=str(policy), k_max=k_max[part],
                                          explain=explains, workers=workers,
                                          semantics=semantics)
            path.parent.mkdir(parents=True, exist_ok=True)
            save(artifact, path)
        monitors[part] = api.open_monitor(artifact, explain_paths=explain_paths,
                                          strategies=strategies and explains,
                                          strategy_bindings=strategy_bindings)
    return monitors


# -- the declarations ----------------------------------------------------------------------

#: A line that starts a declaration (`parser/grammar.lark`), and so ends the one before it.
_DECLARATION = re.compile(
    r"\s*(sort|register|list|event|eventLabel|goal|response|formula)\b|\s*id\s*:")
_EVENT = re.compile(r"\s*event\s+(\w+)\b")


def event_declarations(source: str) -> dict[str, str]:
    """Each event's declaration as the policy source writes it, comments included: from
    `event <name>` to the end of its `well_formed`, which is the first blank line or the next
    declaration. The comment lines that end it are left out: they introduce what follows."""
    lines = source.splitlines()
    out = {}
    for i, line in enumerate(lines):
        m = _EVENT.match(line)
        if not m:
            continue
        j = i + 1
        while j < len(lines) and lines[j].strip() and not _DECLARATION.match(lines[j]):
            j += 1
        block = lines[i:j]
        while block and block[-1].lstrip().startswith("//"):
            block.pop()
        out[m.group(1)] = textwrap.dedent("\n".join(block))
    return out


def read_declarations(policies: Mapping[str, Path]) -> dict[str, dict[str, str]]:
    """`event_declarations` of each part's policy file."""
    return {part: event_declarations(Path(path).read_text())
            for part, path in policies.items()}


# -- the guard -----------------------------------------------------------------------------


def _open_order(key: tuple[SliceId, str]) -> tuple[int, str, str]:
    """A total order on (sequence, part) whatever the id: parts declare string or tuple ids,
    and Python does not order a string against a tuple. String ids keep the order they
    always had (by id, then part); tuple ids come after them."""
    sid, part = key
    return (0, sid, part) if isinstance(sid, str) else (1, repr(sid), part)


class PolicyGuard:
    """Policies in front of the tools (see the module docstring)."""

    name = "steergen"
    #: Whether a turn that ends without a tool call is checked as a `done` (`end_turn`).
    end_check = False
    #: Whether refusals are told in terms of what the call can change (`Explainer.detail`):
    #: off, the monitors' explanations are as the explainer has always given them.
    refusal_detail = False

    def __init__(self, monitors: Mapping[str, Any], mapper: Mapper, *,
                 enforce: bool = True, explain: bool = True,
                 user_message: str | None = None,
                 declarations: Mapping[str, Mapping[str, str]] | None = None,
                 omit: tuple[str, ...] = ()) -> None:
        self.monitors = dict(monitors)
        for monitor in self.monitors.values():
            explainer = getattr(monitor, "explainer", None)
            if explainer is not None:
                explainer.detail = self.refusal_detail
        self.mapper = mapper
        #: part -> event -> its declaration in the policy source (`read_declarations`)
        self.declarations = dict(declarations or {})
        #: headings of the sections left out of what the agent is told (e.g. "Valid next
        #: actions now")
        self.omit = tuple(omit)
        self.enforce = enforce
        self.explain = explain
        self.user_message = user_message
        self.open: set[tuple[str, str]] = set()      # (slice id, part)
        self.log: list[dict[str, Any]] = []
        self._first: dict[str, list[Event]] = {}     # part -> the request's events
        self._started: set[tuple[str, str]] = set()  # sequences given them
        #: id(call) -> (the call, the sequence it named). The call is kept so that its id is
        #: not reused while the entry stands (a refused call is never observed).
        self._routed: dict[int, tuple[ToolCall, SliceId]] = {}
        names = sorted(mapper.result_of, key=len, reverse=True)
        self._result_call = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\(") \
            if names else None
        if user_message is not None:
            self.start(user_message)

    # -- the user's request ---------------------------------------------------------------

    def start(self, text: str) -> None:
        self._first = {}
        for event in self.mapper.request(text):
            self._first.setdefault(event.part, []).append(event)

    def _open(self, event: Event) -> None:
        """Feed the request's events first in a sequence that has not had them."""
        key = (event.slice_id, event.part)
        if key in self._started:
            return
        self._started.add(key)
        for first in self._first.get(event.part, ()):
            result = api.check(self.monitors[event.part], first.into(event.slice_id).raw(),
                               commit=True)
            self.open.add(key)
            self.log.append({"request": first.action, "slice": event.slice_id,
                             "event": first.record(), "accepted": result.accepted,
                             **({} if result.accepted else {"feedback": api.render(result)})})

    def _check(self, event: Event, *, commit: bool = True):
        self._open(event)
        result = api.check(self.monitors[event.part], event.raw(), commit=commit)
        if result.accepted and commit:
            self.open.add((event.slice_id, event.part))
        return result

    # -- the tools ------------------------------------------------------------------------

    @property
    def sequence_tools(self) -> Mapping[str, str]:
        return getattr(self.mapper, "sequence_tools", {})

    def tools(self, tools: list[Any]) -> list[Any]:
        """The tools as the agent sees them: each of `sequence_tools` gets the optional
        `SEQUENCE_ARG` argument."""
        out = []
        for tool in tools:
            if tool.name in self.sequence_tools:
                schema = dict(tool.input_schema)
                schema["properties"] = {**schema.get("properties", {}), SEQUENCE_ARG: {
                    "type": "string",
                    "description": "Only when several sequences are open (the policy monitor "
                                   "says so): the id of the sequence this call is about, "
                                   "exactly as the monitor lists it."}}
                tool = replace(tool, input_schema=schema)
            out.append(tool)
        return out

    def tool_args(self, call: ToolCall) -> dict[str, Any]:
        """The arguments the tool itself is called with: without `SEQUENCE_ARG`."""
        return {k: v for k, v in call.input.items() if k != SEQUENCE_ARG}

    def _sequence(self, call: ToolCall, event: Event) -> Event | Verdict:
        """The event of a call that does not name its sequence, in the sequence the agent
        named, or the only open one of its part; with several open and none named (or one
        named that is not open), the refusal asking the agent to name one."""
        part = self.sequence_tools.get(call.name)
        if part is None or event.part != part:
            return event
        named = str(call.input.get(SEQUENCE_ARG) or "").strip()
        ids = [sid for sid, p in sorted(self.open, key=_open_order) if p == part]
        if named and named in ids:
            self._routed[id(call)] = (call, named)
            return event.into(named)
        if not named and len(ids) == 1:
            # The only open sequence of its part, decided here, not by the mapper's memory.
            self._routed[id(call)] = (call, ids[0])
            return event.into(ids[0])
        if not named and not ids:
            return event
        owing = {sid for sid, p, r in self._ends() if p == part and not r.accepted}
        head = (f"`{call.name}` names {SEQUENCE_ARG}={named!r}, which is not an open sequence"
                if named else f"`{call.name}` does not say which sequence it is about, and "
                              f"{len(ids)} sequences are open")

        def why(marked: bool) -> str:
            listed = "\n".join(f"- {sid}" + (" (still owes an action before it can end)"
                                             if marked and sid in owing else "") for sid in ids)
            return (f"{head}:\n{listed}\nCall it again with the argument {SEQUENCE_ARG} set "
                    "to one of these ids.")
        entry = {"tool": call.name, "accepted": False, "ambiguous": ids, "feedback": why(True)}
        self.log.append(entry)
        if not self.enforce:
            return event
        # How to name a sequence is the interface, told with or without `explain`; which
        # sequence still owes an action is the monitor's, told only with it.
        return Verdict(False, why(self.explain), entry)

    # -- calls ----------------------------------------------------------------------------

    def check(self, call: ToolCall) -> Verdict:
        if call.name == DONE:
            return self._done()
        try:
            event = self.mapper.call(call.name, call.input)
        except MappingError as why:
            return self._unplaced(call, str(why))
        except KeyError as why:
            return self._unplaced(call, str(MappingError(call.name, str(why.args[0]))))
        except (ValueError, TypeError):
            return self._unplaced(call, f"`{call.name}` has an argument that cannot be "
                                        "checked against the policy")
        if event is None:
            return ALLOW
        if isinstance(event, Event):
            event = self._sequence(call, event)
            if isinstance(event, Verdict):
                return event
        events = event if isinstance(event, list) else [event]
        if len(events) > 1:
            # One call, several policies: every one must accept before any commits.
            trial = [(e, self._check(e, commit=False)) for e in events]
            refused = [r for _, r in trial if not r.accepted]
            if self.enforce and refused:
                entry = {"tool": call.name, "slice": events[0].slice_id,
                         "event": [e.record() for e in events], "accepted": False,
                         "feedback": "\n\n".join(self._refusal(e, r) for e, r in trial
                                                 if not r.accepted)}
                self.log.append(entry)
                return Verdict(False, self._told(entry["feedback"]), entry)
        verdicts = [self._check_one(call, e) for e in events]
        return next((v for v in verdicts if not v.allowed), verdicts[0])

    def _unplaced(self, call: ToolCall, why: str) -> Verdict:
        entry = {"tool": call.name, "accepted": False, "feedback": why}
        self.log.append(entry)
        if not self.enforce:
            return Verdict(True, data=entry)
        return Verdict(False, self._told(
            f"This call cannot be checked against the policy: {why}"), entry)

    def _check_one(self, call: ToolCall, event: Event) -> Verdict:
        result = self._check(event)
        entry = {"tool": call.name, "slice": event.slice_id, "event": event.record(),
                 "accepted": result.accepted}
        if not result.accepted:
            entry["feedback"] = self._refusal(event, result)
        self.log.append(entry)
        if result.accepted or not self.enforce:
            return Verdict(True, data=entry)
        return Verdict(False, self._told(entry["feedback"]), entry)

    # -- results --------------------------------------------------------------------------

    def observe(self, call: ToolCall, output: str, is_error: bool) -> None:
        entry = self._routed.pop(id(call), None)
        routed = entry[1] if entry is not None and entry[0] is call else None
        if is_error or call.name == DONE:
            return
        try:
            data = json.loads(output)
        except (TypeError, ValueError):
            return
        for event in self.mapper.results(call.name, self.tool_args(call), data):
            if routed is not None and event.part == self.sequence_tools[call.name]:
                event = event.into(routed)
            result = self._check(event)
            entry = {"result": event.action, "slice": event.slice_id,
                     "event": event.record(), "accepted": result.accepted}
            if not result.accepted:
                entry["feedback"] = api.render(result)
            self.log.append(entry)

    # -- the end --------------------------------------------------------------------------

    def _ends(self) -> list[tuple[SliceId, str, Any]]:
        return [(sid, part, api.check(self.monitors[part], RawEvent(sid, END_ACTION, {}, {}),
                                      commit=False))
                for sid, part in sorted(self.open, key=_open_order)]

    def _done(self) -> Verdict:
        problems = [(sid, part, r) for sid, part, r in self._ends() if not r.accepted]
        entry = {"tool": DONE, "accepted": not problems}
        if problems:
            entry["feedback"] = self._owed(problems)
            self.log.append(entry)
            if self.enforce:
                return Verdict(False, "The task is not finished under the policy."
                               + self._told("\n\n" + entry["feedback"]), entry)
            return Verdict(True, data=entry)
        self.log.append(entry)
        self._end_all()
        return ALLOW

    def end_turn(self) -> Verdict:
        """The agent ended its turn without a tool call (and there is no user to answer it):
        with `end_check`, that is treated as a `done` it did not call. While a sequence still
        owes an action, the agent is told what a refused `done` tells it, and the episode
        goes on; otherwise it ends (`finish` closes the sequences). Without `end_check`, a
        turn's end is not checked."""
        if not self.end_check:
            return ALLOW
        problems = [(sid, part, r) for sid, part, r in self._ends() if not r.accepted]
        if not problems:
            return ALLOW
        feedback = self._owed(problems)
        entry = {"tool": END_OF_TURN, "accepted": False, "feedback": feedback}
        self.log.append(entry)
        if not self.enforce:
            return Verdict(True, data=entry)
        return Verdict(False, "The task is not finished under the policy."
                       + self._told("\n\n" + feedback), entry)

    def _owed(self, problems) -> str:
        """What the agent is told of the sequences that may not end yet."""
        return "\n\n".join(
            f"Sequence {sid}:\n" + self.for_agent(api.render(r))
            + self._guidance(part, sid) + self._name_it(part, sid)
            for sid, part, r in problems)

    def _name_it(self, part: str, sid: SliceId) -> str:
        """For a sequence that owes an action while others of its part are open: how a call
        that does not name its sequence (`sequence_tools`) is sent to this one."""
        tools = sorted(t for t, p in self.sequence_tools.items() if p == part)
        if not tools or sum(p == part for _, p in self.open) < 2:
            return ""
        return (f"\n\nSequence {sid} has an open obligation. Several sequences are open: a "
                f"call to {', '.join(tools)} for this one must pass {SEQUENCE_ARG}={sid!r}.")

    def _guidance(self, part: str, sid: SliceId) -> str:
        """What the sequence may do next, when the artifact has explanation tables."""
        try:
            text = api.to_text(api.guidance(self.monitors[part], sid))
        except ValueError:                   # built without explanations
            return ""
        return "\n\n" + self.for_agent(text)

    def _end_all(self) -> None:
        for sid, part in sorted(self.open, key=_open_order):
            api.end(self.monitors[part], sid)
        self.open.clear()

    def finish(self) -> Verdict:
        problems = [(sid, r) for sid, _, r in self._ends() if not r.accepted]
        self.log.append({"tool": "End", "accepted": not problems})
        if not problems:
            self._end_all()
        return Verdict(not problems, "\n\n".join(
            f"Sequence {sid}:\n" + api.render(r) for sid, r in problems))

    # -- the agent's view of the monitor's output ------------------------------------------

    def _refusal(self, event: Event, result: Any) -> str:
        """The monitor's output on a refused event (`for_agent`), without the `omit`
        sections; and, when its `well_formed` is false (S3b), the event's declaration: the
        condition with the comments that say what each of its fields is."""
        text = _sections(self.for_agent(api.render(result)), self.omit)
        declared = self.declarations.get(event.part, {}).get(event.action)
        if declared and getattr(result, "decision", None) == Decision.REJECT_LOCAL:
            text += (f"\n\n## The condition on {event.action}, as the policy declares it\n"
                     f"```\n{declared}\n```")
        return text

    def _told(self, feedback: str) -> str:
        """What the agent is told of a refusal: the feedback, or nothing without `explain`."""
        return feedback if self.explain else ""

    def for_agent(self, text: str) -> str:
        """The monitor's output, with result events named by the tool that reports them: a
        listed next action that is a result event is dropped (the agent cannot call it), and
        a result event mentioned elsewhere becomes "a <tool> result showing (...)". Listed
        actions are the `- ` bullets; a numbered line is an accepted path, which is kept
        even when it starts with a result event."""
        result_of = self.mapper.result_of
        keep = []
        for line in text.splitlines():
            head = line.lstrip("- ").split("(")[0].split(" ")[0]
            if head in result_of and line.lstrip().startswith("-"):
                continue
            if self._result_call is not None:
                line = self._result_call.sub(
                    lambda m: f"a {result_of[m.group(1)]} result showing (", line)
            keep.append(line)
        return "\n".join(keep)


def _sections(text: str, omit: tuple[str, ...]) -> str:
    """`text` without its `## <heading>` sections named in `omit`."""
    if not omit:
        return text
    keep, skip = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            skip = line[3:].strip() in omit
        if not skip:
            keep.append(line)
    return "\n".join(keep).rstrip()


