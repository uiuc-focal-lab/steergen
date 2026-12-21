"""tau²-bench with our model and guard as the agent; everything else is tau²'s own.

tau² is installed from the checkout at `data/tau2-bench` (see README.md). One task runs
tau²'s own pieces:
- `build_environment(domain)`, the task set `load_tasks(domain, split)`, and
  `build_user("user_simulator", ...)`, the LLM user on the task's scenario. It calls its
  model through LiteLLM, as `bedrock/<id>` or `openai/<id>`, with the keys in
  `secrets/api_keys.env`;
- the `Orchestrator`, which sets the task's initial state, routes messages and runs the
  tools. Telecom's user also has device tools of its own;
- `run_simulation`, which evaluates with `evaluate_simulation`: database, actions,
  communication and natural-language assertions, per the task's reward basis.

Only the agent is ours. A guard's local tools (Agent-C's `action_confirmed`) are offered
to the model and answered inside the agent, never by tau².

`GuardedAgent` speaks tau²'s agent protocol (one message per turn: text or tool calls)
with our model and tau²'s own agent prompt (`LLMAgent`'s instructions and the domain
policy). The guard sits inside the agent. When the model proposes a call
the guard refuses, that call is never sent to tau². The model gets the refusal as that
call's result and tries again, up to `max_refusals` times in a row, before its reply goes
out as text. So the environment and the evaluator only ever see allowed calls.
"""

from __future__ import annotations

import json
import os
from typing import Any

from src.guard import SEQUENCE_ARG

from benchmark.common.agent import CallRecord, Episode
from benchmark.common.guard import Guard, NoGuard, ToolCall
from benchmark.common.llm import (
    DEFAULT_MODEL,
    Message,
    Model,
    Tool,
    is_reasoning,
    litellm_name,
    make_model,
    tool_uses,
)
from benchmark.common.secrets import load_secrets
from benchmark.common.view import Item, tool_line

DOMAINS = ("airline", "retail", "telecom")
#: The first line of every refused call's result; all of it when the guard explains nothing.
FIXED_LINE = "Refused by the policy monitor; the call was not executed."


def _tau2():
    if "tau2" not in __import__("sys").modules:
        quiet()                                  # tau² logs its registry at import
    try:
        import tau2  # noqa: F401
    except ImportError as exc:
        raise ImportError("tau2 is not installed; see benchmark/README.md") from exc


def quiet(level: str = "ERROR") -> None:
    """tau² logs every message at DEBUG through loguru; show only `level` and above."""
    import sys

    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level=level)


def tasks(domain: str, split: str | None = "base") -> list[Any]:
    _tau2()
    from tau2.runner.helpers import load_tasks
    return load_tasks(domain, split)


def task_ids(domain: str, split: str | None = "base") -> list[str]:
    return [t.id for t in tasks(domain, split)]


#: Arguments the agent is offered beyond a tau² tool's own, for every arm (the arms' agents see
#: the same tools: `audit.parity`), and removed before the call reaches tau² (`tau2_args`).
#: `send_certificate` names a user, not the reservation the certificate is for, which the
#: airline reservation policy checks it against (`airline.SEQUENCE_TOOLS`).
EXTRA_ARGS = {"send_certificate": {SEQUENCE_ARG: {
    "type": "string", "description": "The id of the reservation this certificate is for."}}}


def tool_specs(tools) -> list[Tool]:
    """tau² tools as our `Tool`s (name, description, JSON schema), with `EXTRA_ARGS`."""
    out = []
    for t in tools:
        name = t.openai_schema["function"]["name"]
        schema = t.openai_schema["function"].get("parameters") \
            or {"type": "object", "properties": {}}
        if name in EXTRA_ARGS:
            schema = {**schema, "properties": {**schema.get("properties", {}),
                                               **EXTRA_ARGS[name]}}
        out.append(Tool(name, t.openai_schema["function"].get("description", ""), schema))
    return out


def tau2_args(name: str, arguments: dict) -> dict:
    """A call's arguments as tau²'s tool takes them: without `EXTRA_ARGS`."""
    extra = EXTRA_ARGS.get(name, {})
    return {k: v for k, v in arguments.items() if k not in extra}


# -- the agent ----------------------------------------------------------------------------


def _agent_class():
    _tau2()
    from tau2.agent.base_agent import HalfDuplexAgent
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
    from tau2.data_model.message import (
        AssistantMessage,
        MultiToolMessage,
        ToolMessage,
        UserMessage,
    )
    from tau2.data_model.message import ToolCall as Tau2ToolCall

    class GuardedAgent(HalfDuplexAgent):
        """tau²'s half-duplex agent protocol over our `Model`, with a guard."""

        def __init__(self, tools, domain_policy: str, model: Model, guard: Guard,
                     max_refusals: int = 5) -> None:
            super().__init__(tools=tools, domain_policy=domain_policy)
            self.model, self.guard, self.max_refusals = model, guard, max_refusals
            #: tools the guard answers itself (Agent-C's `action_confirmed`)
            self.local = dict(getattr(guard, "local_tools", {}) or {})
            self.specs = tool_specs(tools) + [spec for spec, _ in self.local.values()]
            self.refused: list[CallRecord] = []
            self.local_calls: list[CallRecord] = []
            self.sent: dict[str, ToolCall] = {}      # tool-call id -> the call sent to tau²
            #: the later calls of a message of several, sent one at a time (`_one_at_a_time`)
            self.pending: list[dict] = []

        @property
        def system_prompt(self) -> str:
            return SYSTEM_PROMPT.format(domain_policy=self.domain_policy,
                                        agent_instruction=AGENT_INSTRUCTION)

        def get_init_state(self, message_history=None) -> dict:
            state: dict[str, Any] = {"messages": []}
            for m in message_history or []:
                self._absorb(m, state)
            return state

        def _append(self, state: dict, role: str, blocks: list[dict]) -> None:
            messages: list[Message] = state["messages"]
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"].extend(blocks)
            else:
                messages.append({"role": role, "content": blocks})

        def _absorb(self, message, state: dict) -> None:
            """Add a tau² message (user text, tool results, our own reply) to the state."""
            if isinstance(message, MultiToolMessage):
                for tm in message.tool_messages:
                    self._absorb(tm, state)
            elif isinstance(message, ToolMessage):
                call = self.sent.get(message.id, ToolCall("", {}, message.id))
                self.guard.observe(call, message.content or "", bool(message.error))
                self._append(state, "user", [{"toolResult": {
                    "toolUseId": message.id, "content": [{"text": message.content or ""}],
                    "status": "error" if message.error else "success"}}])
            elif isinstance(message, UserMessage):
                self._append(state, "user", [{"text": message.content or "(no text)"}])
            elif isinstance(message, AssistantMessage):
                blocks = [{"text": message.content}] if message.content else []
                blocks += [{"toolUse": {"toolUseId": c.id, "name": c.name,
                                        "input": c.arguments}}
                           for c in message.tool_calls or []]
                self._append(state, "assistant", blocks or [{"text": "(empty)"}])

        def _tool_call(self, use: dict) -> ToolCall:
            return ToolCall(use["name"], dict(use.get("input") or {}), use["toolUseId"])

        def _send(self, use: dict):
            """Send one call to tau² (its toolUse block is already in the state)."""
            self.sent[use["toolUseId"]] = self._tool_call(use)
            # tau² forbids text and tool calls in one message: keep the call
            return AssistantMessage(role="assistant", content=None, tool_calls=[
                Tau2ToolCall(id=use["toolUseId"], name=use["name"],
                             arguments=tau2_args(use["name"], dict(use.get("input") or {})))])

        def _not_executed(self, uses: list[dict]) -> list[dict]:
            return [{"toolResult": {"toolUseId": u["toolUseId"], "content": [{"text": (
                "Not executed: another call in the same message was refused. Call it again "
                "if it is still needed.")}], "status": "error"}} for u in uses]

        def _refusal(self, use: dict, verdict) -> dict:
            self.refused.append(CallRecord(use["name"], dict(use.get("input") or {}), False,
                                           feedback=verdict.feedback))
            # without feedback (explain=False) the first line is all it says
            text = FIXED_LINE + (f"\n{verdict.feedback}" if verdict.feedback else "")
            return {"toolResult": {"toolUseId": use["toolUseId"],
                                   "content": [{"text": text}], "status": "error"}}

        def generate_next_message(self, message, state: dict):
            """One call at a time (every domain policy: "You should only make one tool call at
            a time"; `pending`): when the model writes several calls in one message,
            they run in order, each checked by the guard after the results of the earlier ones
            were observed, so no call is judged on facts its own message has changed. Nothing
            is asked of the model in between; it sees its message and every result, as when
            the calls run together. The baseline, which refuses nothing, gets the same results
            as if they had run together."""
            if self.pending and not isinstance(message, (ToolMessage, MultiToolMessage)):
                # the simulation moved on (should not happen): the rest did not run
                self._append(state, "user", self._not_executed(self.pending))
                self.pending = []
            self._absorb(message, state)
            if getattr(self.guard, "resample", False):
                return self._agentc_turn(state)
            refusals = 0
            if self.pending:
                use, rest = self.pending[0], self.pending[1:]
                self.pending = []
                verdict = self.guard.check(self._tool_call(use))
                if verdict.allowed:
                    self.pending = rest
                    return self._send(use), state
                self._append(state, "user", [self._refusal(use, verdict)]
                             + self._not_executed(rest))
                refusals = 1
            for _ in range(self.max_refusals + 1 - refusals):
                reply = self.model.respond(self.system_prompt, state["messages"], self.specs)
                content = [b for b in reply.message.get("content", [])
                           if not ("text" in b and not b["text"].strip())]
                uses = tool_uses({"content": content})
                if not uses:
                    text = "\n".join(b["text"] for b in content if "text" in b) or "..."
                    out = AssistantMessage.text(content=text)
                    self._append(state, "assistant", [{"text": text}])
                    return out, state
                local = [u["name"] in self.local for u in uses]
                if not any(local):
                    # one at a time: the first call now, each later one after the earlier
                    # results (`pending`); the model's whole message goes into its state
                    verdict = self.guard.check(self._tool_call(uses[0]))
                    self._append(state, "assistant", [{"toolUse": u} for u in uses])
                    if verdict.allowed:
                        self.pending = uses[1:]
                        return self._send(uses[0]), state
                    # refused: nothing is sent to tau²; the model sees why
                    self._append(state, "user", [self._refusal(uses[0], verdict)]
                                 + self._not_executed(uses[1:]))
                    continue
                verdicts = [self.guard.check(self._tool_call(u)) for u in uses]
                if all(v.allowed for v in verdicts):
                    # the guard's own tools run here; tau² never sees them
                    self._append(state, "assistant", [{"toolUse": u} for u in uses])
                    results = []
                    for u, is_local in zip(uses, local, strict=True):
                        args = dict(u.get("input") or {})
                        if is_local:
                            text = self.local[u["name"]][1](args)
                            self.guard.observe(ToolCall(u["name"], args, u["toolUseId"]),
                                               text, False)
                            self.local_calls.append(CallRecord(u["name"], args, True, text))
                            status = "success"
                        else:
                            text, status = ("Not executed: send this call again on its own.",
                                            "error")
                        results.append({"toolResult": {"toolUseId": u["toolUseId"],
                                                       "content": [{"text": text}],
                                                       "status": status}})
                    self._append(state, "user", results)
                    continue
                # a guard's local tool among them, refused elsewhere: nothing is sent
                self._append(state, "assistant", [{"toolUse": u} for u in uses])
                self._append(state, "user", [
                    self._refusal(u, v) if not v.allowed else self._not_executed([u])[0]
                    for u, v in zip(uses, verdicts, strict=True)])
            text = "I am unable to complete this request within the policy."
            self._append(state, "assistant", [{"text": text}])
            return AssistantMessage.text(content=text), state

        def _agentc_turn(self, state: dict):
            """One agent turn exactly as Agent-C's `_generate_from_closed_model` produces
            it, for a guard with `resample = True` (benchmark/agentc):
            - sample; a reply without a tool call is returned as it is;
            - only the first tool call counts; if the guard's `propose` refuses it
              (incomplete, unconvertible, or failing the spec), nothing is added to the
              conversation and the same prompt is sampled again, up to `max_fn_iters`
              attempts;
            - an accepted call is emitted with the guard's converted arguments and the
              text the model wrote alongside it;
            - if every attempt is refused, the turn is the guard's `give_up` text.
            The guard's local tools (`action_confirmed`) run here, where Agent-C's
            benchmark environment would have run them, and the turn continues."""
            while True:
                for _ in range(self.guard.max_fn_iters):
                    reply = self.model.respond(self.system_prompt, state["messages"],
                                               self.specs)
                    content = [b for b in reply.message.get("content", [])
                               if not ("text" in b and not b["text"].strip())]
                    text = "\n".join(b["text"] for b in content if "text" in b)
                    uses = tool_uses({"content": content})
                    if not uses:
                        text = text or "..."
                        self._append(state, "assistant", [{"text": text}])
                        return AssistantMessage.text(content=text), state
                    use = uses[0]
                    raw = dict(use.get("input") or {})
                    ok, args, why = self.guard.propose(
                        ToolCall(use["name"], raw, use["toolUseId"]), text)
                    if ok:
                        break
                    self.refused.append(CallRecord(use["name"], raw, False,
                                                   feedback=f"Agent-C refused ({why}); "
                                                            "re-sampled"))
                else:
                    text = self.guard.give_up
                    self._append(state, "assistant", [{"text": text}])
                    return AssistantMessage.text(content=text), state
                blocks = ([{"text": text}] if text else []) + [{"toolUse": {
                    "toolUseId": use["toolUseId"], "name": use["name"], "input": args}}]
                self._append(state, "assistant", blocks)
                if use["name"] in self.local:
                    output = self.local[use["name"]][1](args)
                    self.guard.observe(ToolCall(use["name"], args, use["toolUseId"]),
                                       output, False)
                    self.local_calls.append(CallRecord(use["name"], args, True, output))
                    self._append(state, "user", [{"toolResult": {
                        "toolUseId": use["toolUseId"], "content": [{"text": output}],
                        "status": "success"}}])
                    continue
                self.sent[use["toolUseId"]] = ToolCall(use["name"], args, use["toolUseId"])
                out = AssistantMessage(role="assistant", content=text or None,
                                       tool_calls=[Tau2ToolCall(id=use["toolUseId"],
                                                                name=use["name"],
                                                                arguments=tau2_args(
                                                                    use["name"], args))])
                return out, state

        def set_seed(self, seed: int) -> None:
            pass

    return GuardedAgent


def scripted_user(lines: list[str]):
    """A tau² user that says `lines` in order, then stops (`###STOP###`): for trying the
    pipeline without a model for the user."""
    _tau2()
    from tau2.data_model.message import UserMessage
    from tau2.user.user_simulator import UserSimulator
    from tau2.user.user_simulator_base import STOP

    class ScriptedUser(UserSimulator):
        def __init__(self) -> None:
            super().__init__(llm="scripted", instructions="scripted")
            self.lines = list(lines)

        def generate_next_message(self, message, state):
            text = self.lines.pop(0) if self.lines else STOP
            reply = UserMessage.text(content=text)
            state.messages.append(reply)
            return reply, state

        def set_seed(self, seed: int) -> None:
            pass

    return ScriptedUser()


# -- browsing the data --------------------------------------------------------------------


def _task(domain: str, task_id: str | int, split: str | None):
    all_tasks = tasks(domain, split)
    return (all_tasks[task_id] if isinstance(task_id, int)
            else next(t for t in all_tasks if t.id == str(task_id)))


def item(domain: str, task_id: str | int, *, guard: Guard | Any = None,
         split: str | None = "base") -> Item:
    """One task: its scenario, its evaluation criteria, and the agent's and the user
    simulator's inputs as `run_task` builds them. With a guard (or a guard factory such as
    `agentc_guard(domain)`), the tools include the guard's local ones."""
    _tau2()
    quiet()
    from tau2.orchestrator.orchestrator import DEFAULT_FIRST_AGENT_MESSAGE
    from tau2.runner.build import build_environment, build_user

    task = _task(domain, task_id, split)
    environment = build_environment(domain)
    guard = NoGuard() if guard in (None, "none") else guard
    if not hasattr(guard, "check"):
        guard = guard(environment)
    agent = _agent_class()(environment.get_tools(), environment.get_policy(), None, guard)
    user = build_user("user_simulator", environment, task, llm=litellm_name(DEFAULT_MODEL))
    record = json.loads(task.model_dump_json())
    criteria = record.pop("evaluation_criteria") or {}
    user_side = {"kind": "tau²'s LLM user simulator (build_user('user_simulator'))",
                 "the simulator's system prompt": user.system_prompt}
    user_tools = getattr(user, "tools", None)
    if user_tools:
        user_side["the simulator's own tools"] = "\n".join(tool_line(t)
                                                           for t in tool_specs(user_tools))
    extras = {}
    if getattr(guard, "spec", None):
        extras[f"{guard.name} spec"] = guard.spec
    if getattr(guard, "resample", False):
        extras["Agent-C's turn"] = (
            f"Only the first tool call of a reply counts. A refused call is dropped and the "
            f"same prompt re-sampled, up to {guard.max_fn_iters} attempts; then the agent's "
            f"turn to the user is:\n{guard.give_up}")
    return Item(
        "tau2", f"{domain}/{task.id}",
        task={k: v for k, v in record.items() if v not in (None, [], {})},
        constraints={
            "passed_when": "reward 1.0: the product of the checks in reward_basis "
                           "(evaluate_simulation)",
            **criteria,
            "domain policy": "the agent's system prompt carries the domain policy"},
        system=agent.system_prompt,
        first_message=(f"(none written in advance) The agent's first turn is tau²'s fixed "
                       f"greeting {DEFAULT_FIRST_AGENT_MESSAGE.content!r}; the user "
                       "simulator then writes the first user turn from its prompt (see "
                       "'The user side')."),
        tools=agent.specs,
        user=user_side,
        extras=extras)


def overview(domain: str, split: str | None = "base") -> list[dict]:
    """One row per task: id, what the user calls about, and what the reward is based on."""
    rows = []
    for t in tasks(domain, split):
        instructions = t.user_scenario.instructions
        reason = getattr(instructions, "reason_for_call", None) or str(instructions)
        criteria = t.evaluation_criteria
        rows.append({"id": t.id, "reason_for_call": reason,
                     "expected_actions": len(criteria.actions or []) if criteria else 0,
                     "reward_basis": [str(getattr(b, "value", b)) for b in
                                      (criteria.reward_basis if criteria else [])]})
    return rows


# -- one task -----------------------------------------------------------------------------


def run_task(domain: str, task_id: str | int, *, model: Model | str | None = None,
             user_model: str | list[str] | None = None, guard: Guard | str | None = None,
             split: str | None = "base", max_steps: int = 200, max_errors: int = 10,
             seed: int = 300, evaluate: bool = True, max_refusals: int = 5) -> Episode:
    """Run one tau² task (by id, or by position in the split) and evaluate it.

    `user_model` is a LiteLLM model string for tau²'s user simulator (`bedrock/<id>` or
    `openai/<id>`); by default the agent's own model. It runs at temperature 0, except on
    OpenAI reasoning models, which take none. A list of strings gives a scripted user
    instead (`scripted_user`).
    """
    load_secrets()
    _tau2()
    quiet()
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner.build import build_environment, build_user
    from tau2.runner.simulation import run_simulation

    task = _task(domain, task_id, split)
    model = make_model(model)
    guard = NoGuard() if guard in (None, "none") else guard
    if isinstance(guard, str):
        raise ValueError(f"no built-in guard {guard!r} for tau2; pass a Guard, or a "
                         "factory such as benchmark.agentc.guard.agentc_guard(domain)")
    if user_model is None:
        user_model = litellm_name(model.name if model.name != "scripted" else DEFAULT_MODEL)
    os.environ.setdefault("AWS_REGION_NAME", os.environ.get("AWS_REGION", "us-east-1"))

    environment = build_environment(domain)
    if not hasattr(guard, "check"):              # a factory that needs the environment
        guard = guard(environment)
    agent = _agent_class()(environment.get_tools(), environment.get_policy(), model, guard,
                           max_refusals=max_refusals)
    if isinstance(user_model, list):
        user = scripted_user(user_model)
    else:
        user = build_user("user_simulator", environment, task, llm=user_model,
                          llm_args={} if is_reasoning(user_model) else {"temperature": 0.0})
    orchestrator = Orchestrator(domain=domain, agent=agent, user=user,
                                environment=environment, task=task, max_steps=max_steps,
                                max_errors=max_errors, seed=seed)
    episode = Episode("tau2", f"{domain}/{task.id}", model.name, guard.name,
                      agent.system_prompt)
    episode.extra["guard_log"] = getattr(guard, "log", None)
    try:
        if evaluate:
            simulation = run_simulation(orchestrator)
        else:
            simulation = orchestrator.run()
    except Exception as exc:
        episode.stop, episode.error = "error", f"{type(exc).__name__}: {exc}"
        return episode
    episode.stop = str(simulation.termination_reason)
    episode.messages = _converse_view(simulation.messages)
    episode.calls = _calls(simulation.messages) + agent.local_calls + agent.refused
    end = guard.finish()
    episode.end_verdict = {"allowed": end.allowed, "feedback": end.feedback}
    episode.seconds = round(float(simulation.duration or 0), 2)
    if simulation.reward_info is not None:
        info = simulation.reward_info
        episode.score = json.loads(info.model_dump_json())
        episode.score["passed"] = info.reward == 1.0
    episode.extra["simulation"] = json.loads(simulation.model_dump_json())
    return episode


def _converse_view(messages) -> list[Message]:
    """tau²'s messages as Converse-style dicts, so `Episode.transcript()` can print them."""
    out: list[Message] = []
    for m in messages:
        role = getattr(m, "role", "")
        if role == "tool":
            tag = "user" if getattr(m, "requestor", "assistant") == "assistant" else "tool"
            out.append({"role": tag, "content": [{"toolResult": {
                "toolUseId": m.id, "content": [{"text": m.content or ""}],
                "status": "error" if m.error else "success"}}]})
            continue
        blocks = [{"text": m.content}] if getattr(m, "content", None) else []
        blocks += [{"toolUse": {"toolUseId": c.id, "name": c.name, "input": c.arguments}}
                   for c in getattr(m, "tool_calls", None) or []]
        out.append({"role": "assistant" if role == "assistant" else "user", "content": blocks})
    return out


def _calls(messages) -> list[CallRecord]:
    results = {m.id: m for m in messages if getattr(m, "role", "") == "tool"}
    out = []
    for m in messages:
        if getattr(m, "role", "") != "assistant":
            continue
        for c in m.tool_calls or []:
            r = results.get(c.id)
            out.append(CallRecord(c.name, c.arguments, True, (r.content or "") if r else "",
                                  bool(r.error) if r else False))
    return out
