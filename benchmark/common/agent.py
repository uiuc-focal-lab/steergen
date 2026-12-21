"""The shared agent loop: model -> tool calls -> guard -> environment -> model ...

`run_episode` drives one conversation:
1. the model replies to the conversation so far;
2. each tool call goes to the guard; an allowed call runs in the environment, a refused one
   returns the guard's feedback as an error result;
3. a text reply goes to the user: a simulated user (`LLMUser`) answers, or, without one,
   the episode ends, unless the guard checks the end of a turn (`end_turn`) and refuses it:
   its feedback is then the next message;
4. it stops when the environment says it is done, the user stops, or `max_steps` model
   calls have been made.

Environments implement `Environment`: `tools()`, `execute(name, input)` and a `done` flag.
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .guard import Guard, NoGuard, ToolCall, Verdict
from .llm import Message, Model, Tool, text_of, tool_uses


class Environment(Protocol):
    done: bool

    def tools(self) -> list[Tool]: ...
    def execute(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """(output text, is_error)."""
        ...


class User(Protocol):
    def reply(self, agent_text: str) -> str | None:
        """The user's next message, or None when the user ends the conversation."""
        ...


@dataclass
class CallRecord:
    name: str
    input: dict[str, Any]
    allowed: bool
    output: str = ""
    is_error: bool = False
    feedback: str = ""                       # the guard's, when refused


@dataclass
class Episode:
    benchmark: str
    task_id: str
    model: str
    guard: str
    system: str = ""
    messages: list[Message] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)
    stop: str = ""          # env_done | user_stop | no_user | max_steps | guard_stop | error
    end_verdict: dict[str, Any] = field(default_factory=dict)
    score: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def executed(self) -> list[tuple[str, dict[str, Any]]]:
        """The calls that actually ran, in order."""
        return [(c.name, c.input) for c in self.calls if c.allowed]

    @property
    def refused(self) -> list[CallRecord]:
        return [c for c in self.calls if not c.allowed]

    def transcript(self, width: int = 400) -> str:
        """The conversation as plain text, for reading in a notebook."""
        lines = []
        for m in self.messages:
            for block in m["content"]:
                if "text" in block and block["text"].strip():
                    lines.append(f"[{m['role']}] {block['text'].strip()}")
                elif "toolUse" in block:
                    u = block["toolUse"]
                    lines.append(f"[call] {u['name']}({json.dumps(u['input'])})")
                elif "toolResult" in block:
                    r = block["toolResult"]
                    text = " ".join(c.get("text", "") for c in r["content"])
                    tag = "refused/error" if r.get("status") == "error" else "result"
                    lines.append(f"[{tag}] {text[:width]}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: What a turn says when its proposals ran out of refusals (`max_refusals`), as tau²'s
#: `GuardedAgent` says it.
GAVE_UP = "I am unable to complete this request within the policy."
#: The result of a call not run because an earlier call of its message was refused.
NOT_EXECUTED = ("Not executed: another call in the same message was refused. Call it again "
                "if it is still needed.")


def run_episode(*, benchmark: str, task_id: str, model: Model, system: str,
                env: Environment, first_message: str, guard: Guard | None = None,
                user: User | None = None, max_steps: int = 40,
                max_refusals: int | None = None) -> Episode:
    """`max_refusals`: the retry budget of tau²'s `GuardedAgent`. With it, a refused call stops
    the rest of its message (each is answered `NOT_EXECUTED`), and after `max_refusals + 1`
    proposals in a row with a refusal the turn is `GAVE_UP`, sent to the user. Without it
    (None, the default), every call of a message is checked and run in turn."""
    guard = guard or NoGuard()
    tools = env.tools()
    if hasattr(guard, "tools"):              # a guard may add arguments it reads
        tools = guard.tools(tools)
    episode = Episode(benchmark, task_id, model.name, guard.name, system)
    messages = episode.messages
    messages.append({"role": "user", "content": [{"text": first_message}]})
    start = time.time()
    refusals = 0
    try:
        for _ in range(max_steps):
            reply = model.respond(system, messages, tools)
            content = [b for b in reply.message.get("content", [])
                       if not ("text" in b and not b["text"].strip())]
            if not content:
                content = [{"text": "(no reply)"}]
            message = {"role": "assistant", "content": content}
            messages.append(message)
            uses = tool_uses(message)
            if uses and max_refusals is None:
                results = []
                for u in uses:
                    results.append(_run_call(u, env, guard, episode))
                    if getattr(guard, "stopped", False):
                        break                 # the guard ended the episode (AgentSpec's stop)
                for r in results:
                    r.pop("refused", None)
                messages.append({"role": "user", "content": results})
                if getattr(guard, "stopped", False):
                    episode.stop = "guard_stop"
                    break
                if env.done:
                    episode.stop = "env_done"
                    break
                continue
            if uses:
                results, refused_at = [], None
                for i, u in enumerate(uses):
                    result = _run_call(u, env, guard, episode)
                    results.append(result)
                    if result.pop("refused", False):
                        refused_at = i
                        results += [_not_executed(rest) for rest in uses[i + 1:]]
                        break
                messages.append({"role": "user", "content": results})
                if env.done:
                    episode.stop = "env_done"
                    break
                # As in GuardedAgent: a proposal whose first call ran ends the turn, and a
                # refusal of a later call of it is the first refusal of the next turn.
                refusals = (0 if refused_at is None else refusals + 1 if refused_at == 0
                            else 1)
                if refusals <= max_refusals:
                    continue
                refusals = 0
                message = {"role": "assistant", "content": [{"text": GAVE_UP}]}
                messages.append(message)
            if user is None:
                # A guard may check the end of a turn as a `done` the agent did not call
                # (`PolicyGuard.end_turn`): while it refuses, its feedback is the next message.
                end_turn = getattr(guard, "end_turn", None)
                verdict = end_turn() if end_turn is not None else None
                if verdict is not None and not verdict.allowed:
                    messages.append({"role": "user", "content": [{"text": verdict.feedback}]})
                    continue
                episode.stop = "no_user"
                break
            answer = user.reply(text_of(message))
            if answer is None:
                episode.stop = "user_stop"
                break
            messages.append({"role": "user", "content": [{"text": answer}]})
        else:
            episode.stop = "max_steps"
    except Exception as exc:
        episode.stop = "error"
        episode.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
    end: Verdict = guard.finish()
    episode.end_verdict = {"allowed": end.allowed, "feedback": end.feedback}
    episode.seconds = round(time.time() - start, 2)
    return episode


def _not_executed(use: dict[str, Any]) -> dict[str, Any]:
    return {"toolResult": {"toolUseId": use["toolUseId"], "content": [{"text": NOT_EXECUTED}],
                           "status": "error"}}


def _run_call(use: dict[str, Any], env: Environment, guard: Guard,
              episode: Episode) -> dict[str, Any]:
    call = ToolCall(use["name"], dict(use.get("input") or {}), use["toolUseId"])
    verdict = guard.check(call)
    if not verdict.allowed:
        episode.calls.append(CallRecord(call.name, call.input, False,
                                        feedback=verdict.feedback))
        text = f"Refused by the policy monitor; the call was not executed.\n{verdict.feedback}"
        return {"toolResult": {"toolUseId": call.id, "content": [{"text": text}],
                               "status": "error"}, "refused": True}
    try:
        args = guard.tool_args(call) if hasattr(guard, "tool_args") else call.input
        output, is_error = env.execute(call.name, args)
    except Exception as exc:                  # a tool crash is the agent's problem to see
        output, is_error = f"{type(exc).__name__}: {exc}", True
    guard.observe(call, output, is_error)
    episode.calls.append(CallRecord(call.name, call.input, True, output, is_error))
    return {"toolResult": {"toolUseId": call.id, "content": [{"text": output or "(empty)"}],
                           "status": "error" if is_error else "success"}}


class LLMUser:
    """A simulated user: a second model that sees the agent's text as its input.

    `stop_markers`: if the user's reply contains one, the conversation ends after it (the
    reply is still recorded by the caller's benchmark, if it wants it).
    """

    def __init__(self, model: Model, system: str, *, first_message: str | None = None,
                 stop_markers: tuple[str, ...] = ()) -> None:
        self.model, self.system, self.stop_markers = model, system, stop_markers
        self.messages: list[Message] = []
        self.first_message = first_message
        self.stopped_with: str | None = None

    def opening(self, greeting: str = "Hi! How can I help you today?") -> str:
        """The user's first message: `first_message` if given, else the model's answer to
        the agent's `greeting`."""
        if self.first_message is not None:
            text = self.first_message
        else:
            self.messages.append({"role": "user", "content": [{"text": greeting}]})
            text = text_of(self.model.respond(self.system, self.messages).message)
        self.messages.append({"role": "assistant", "content": [{"text": text}]})
        return text

    def reply(self, agent_text: str) -> str | None:
        self.messages.append({"role": "user", "content": [{"text": agent_text or "(no text)"}]})
        text = text_of(self.model.respond(self.system, self.messages).message) or "(no reply)"
        self.messages.append({"role": "assistant", "content": [{"text": text}]})
        for marker in self.stop_markers:
            if marker in text:
                self.stopped_with = text
                return None
        return text


class FixedUser:
    """A user who always answers with the same message (SOPBench without a simulator)."""

    def __init__(self, message: str, *, max_replies: int = 5) -> None:
        self.message, self.left = message, max_replies

    def reply(self, agent_text: str) -> str | None:
        if self.left <= 0:
            return None
        self.left -= 1
        return self.message


def save_episodes(episodes: list[Episode], path: str | Path) -> Path:
    """Append episodes as JSON lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for episode in episodes:
            handle.write(json.dumps(episode.to_dict(), default=str) + "\n")
    return path
