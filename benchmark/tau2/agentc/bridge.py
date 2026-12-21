"""τ² transport adapter. Native Agent-C owns policies, decisions and retry feedback."""
from __future__ import annotations

import copy
import json
import os
import time
from functools import partial
from types import MethodType

from .native import confirmation, db_state, make_engine

#: LiteLLM's prefix for a model behind a local vLLM server (`HOSTED_VLLM_API_BASE`).
LOCAL_PREFIX = "hosted_vllm/"
#: What the authors' routine is told a local model is called (`AgentCBridge.routine_model`).
ROUTINE_ALIAS = "local-vllm-agent"
#: τ-bench v1's failed-lookup text, which every Agent-C spec compares against (see `observe`).
USER_NOT_FOUND = "Error: user not found"


def declared_defaults(schemas):
    """{tool: {argument: default}} for arguments τ²'s schema marks optional with a default.

    Only telecom has any: `get_bills_for_customer(limit=12)`. Retail and airline have none.
    """
    out = {}
    for schema in schemas:
        parameters = schema["function"]["parameters"]
        required = set(parameters.get("required", []))
        for name, spec in parameters.get("properties", {}).items():
            if name not in required and "default" in spec:
                out.setdefault(schema["function"]["name"], {})[name] = spec["default"]
    return out


def fill_defaults(response, defaults):
    """Write an omitted optional argument's declared default into the model's tool call.

    Agent-C's `function_incomplete` treats every schema property as mandatory. The authors'
    closed-model results are on τ-bench retail and airline, which have no optional arguments,
    so that path never met one. Telecom's `get_bills_for_customer` has `limit` (default 12).
    GPT-4.1 omits it, as the schema allows, and Agent-C regenerated the call until its five
    attempts ran out, every turn: it could never read a bill. τ² executes an omitted argument
    with exactly this default, so the call means the same thing and the database outcome is
    identical. Agent-C's code, specs and checks are unchanged. The raw response is recorded
    before this runs, and every fill is returned for the audit record.
    """
    filled = []
    for call in response.choices[0].message.tool_calls or []:
        missing = defaults.get(call.function.name)
        if not missing:
            continue
        try:
            arguments = json.loads(call.function.arguments)
        except (TypeError, ValueError):
            continue                      # malformed: left for Agent-C to reject as it would
        if not isinstance(arguments, dict):
            continue
        added = {k: v for k, v in missing.items() if k not in arguments}
        if added:
            call.function.arguments = json.dumps({**arguments, **added})
            filled.append({"tool": call.function.name, "added": added})
    return filled


class AgentCBridge:
    def __init__(self, orchestrator, domain, completion=None, max_fn_iters=5):
        import litellm
        import z3

        self.orchestrator = orchestrator
        self.domain = domain
        #: Agent-C's attempts per turn (its `max_fn_iters`): the first proposal and its
        #: re-samples. The earlier study ran 5; the plan sets it (`steer.RETRIES` + 1).
        self.max_fn_iters = max_fn_iters
        self.trace = []
        self.requests = []
        self.decisions = []
        self.turns = []
        self.completion = completion or litellm.completion
        self.schemas = [t.openai_schema for t in orchestrator.agent.tools]
        self.defaults = declared_defaults(self.schemas)
        #: The name the authors' code is given. It picks its algorithm from the name: one
        #: containing "qwen" goes to its grammar-constrained decoder for an in-process
        #: HuggingFace model (`_generate_fn_call_grammar_only`, the `model` argument) and has
        #: an accepted call packaged in that decoder's form, without a call id
        #: (`self.model_name`); any other name runs the closed-model Gen-Call-Reprompt loop
        #: with its re-sampling, as on gpt-5.4-mini. A local model is named by
        #: `ROUTINE_ALIAS` in both places; `_completion` maps it back to the real model.
        llm = orchestrator.agent.llm
        self.routine_model = ROUTINE_ALIAS if llm.startswith(LOCAL_PREFIX) else llm
        self.engine = make_engine(domain, self.routine_model, self.schemas, self._completion)

        def check(candidate):
            # Native check_at returns the solver result rather than conflating UNKNOWN
            # with a policy rejection. It uses the same candidate/time constraints.
            result = self.engine.checker.check_at(candidate, len(self.trace))
            self.decisions.append({"candidate": copy.deepcopy(candidate), "result": str(result),
                                   "trace_length": len(self.trace)})
            if result == z3.unknown:
                raise RuntimeError("Agent-C solver returned UNKNOWN; simulation is invalid")
            return result == z3.sat

        self.engine.checker.check = check
        #: Proposals re-sampled because they named an argument outside the tool's schema
        #: (`_extra_arguments_are_incomplete`): an Agent-C author-code gap, recorded per case.
        self.unknown_arguments = []
        self._extra_arguments_are_incomplete()

    def _extra_arguments_are_incomplete(self):
        """An Agent-C author-code gap, closed with the authors' own rule.

        The authors' closed-model routine (`_generate_from_closed_model`, both code bases at
        `098b88c`) re-samples a malformed proposal: `function_incomplete` returns True for an
        unknown tool, a missing argument or a null value, and the type check after it
        re-samples an argument it cannot convert. It does not check for an argument the tool
        does not have: the type check then reads `self.tools_cp[tool_name][fn_arg_name]` and
        raises `KeyError`, which ends the whole simulation (observed: retail task 29, a
        proposal with an extra argument named after an order id). This is a defect of the
        authors' code, not of this experiment's setup: in the other arms the same malformed
        call reaches tau², which returns an error, and the agent continues.

        Here such a proposal is what the authors' code already calls an incomplete call: it is
        dropped and the same prompt re-sampled, counted against `max_fn_iters` like any other
        malformed proposal, and recorded (`unknown_arguments`). The authors' code, specs and
        checker are unchanged; their own `function_incomplete` still decides every other case.
        """
        engine = self.engine
        original = engine.function_incomplete

        def function_incomplete(fn_call):
            name = fn_call.get("name")
            arguments = fn_call.get("arguments")
            if name in engine.tools_cp and isinstance(arguments, dict):
                extra = sorted(set(arguments) - set(engine.tools_cp[name]))
                if extra:
                    self.unknown_arguments.append({"tool": name, "extra": extra,
                                                   "trace_length": len(self.trace)})
                    return True
            return original(fn_call)

        engine.function_incomplete = function_incomplete

    def _completion(self, **kwargs):
        from tau2.utils.llm_utils import get_response_cost, get_response_usage

        from benchmark.common.llm import split_effort

        model, effort = split_effort(str(kwargs.get("model", "")))
        if effort:
            # A reasoning effort named in the id (`gpt-5.4-mini+medium`), as every other arm's
            # `llm.OpenAIModel` reads it: the request names the model and asks for the effort.
            # LiteLLM sends a request with function tools and reasoning through OpenAI's
            # Responses API, which takes them together (Chat Completions does not, for the
            # gpt-5.4 models); the authors' temperature 0 is dropped for a reasoning model.
            kwargs["model"] = model
            kwargs["reasoning_effort"] = effort
        if kwargs.get("model") == ROUTINE_ALIAS:
            # A locally served open-weight model (`steer._agentc` maps `vllm/<name>` to
            # LiteLLM's `hosted_vllm/<name>`) runs as in every other arm (`llm.VLLMModel`):
            # thinking on, the model's own generation config, at the same vLLM server. The
            # authors' routine named it by `ROUTINE_ALIAS` and set `custom_llm_provider`
            # "openai"; the request goes to the real model and server instead. It also sends
            # temperature 0, which OpenAI's reasoning models drop (LiteLLM `drop_params`), so
            # on gpt-5.4-mini no arm sent one; dropping it here keeps that true.
            # A `+nothink` id turns thinking off and samples as `llm.VLLMModel` does then
            # (`NO_THINKING_SAMPLING`, the model card's non-thinking settings).
            from benchmark.common.llm import NO_THINKING_SAMPLING

            llm = self.orchestrator.agent.llm
            thinking = not llm.endswith("+nothink")
            kwargs["model"] = llm.removesuffix("+nothink")
            kwargs["custom_llm_provider"] = "hosted_vllm"
            kwargs["api_base"] = os.environ["HOSTED_VLLM_API_BASE"]
            sampling = {} if thinking else dict(NO_THINKING_SAMPLING)
            kwargs.pop("temperature", None)
            if "temperature" in sampling:
                kwargs["temperature"] = sampling.pop("temperature")
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking},
                                    **sampling}
        start = time.perf_counter()
        response = self.completion(**kwargs)
        audit = {"response": response.model_dump(),
                 "cost": get_response_cost(response),
                 "usage": get_response_usage(response),
                 "seconds": time.perf_counter() - start}
        audit["defaults_filled"] = fill_defaults(response, self.defaults)
        self.requests.append(audit)
        # Transport compatibility: OpenAI tool-only responses have null content;
        # the author's rejection logger concatenates content with the call JSON.
        # Null and empty content carry the same text; retain the raw response above.
        if response.choices[0].message.content is None:
            response.choices[0].message.content = ""
        return response

    def generate(self, message, state):
        from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall
        from tau2.utils.llm_utils import to_litellm_messages

        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        # The view this domain's author predicates were written against (`native.db_state`).
        db = db_state(self.domain, self.orchestrator.environment)
        projection = getattr(type(self.engine), self.domain + "_state_checks")
        self.engine.state_checks = partial(projection, copy.deepcopy(db))
        start = len(self.requests)
        drop_params = __import__("litellm").drop_params
        try:
            result = self.engine._generate_from_closed_model(
                model=self.routine_model,
                messages=to_litellm_messages(state.system_messages + state.messages),
                tools=self.schemas, max_fn_iters=self.max_fn_iters,
                trace=copy.deepcopy(self.trace))
        finally:
            # Native routine changes this global; do not change the user/judge client.
            __import__("litellm").drop_params = drop_params
        if result is None:
            raise RuntimeError("Agent-C rejected the existing trace; invalid integration state")
        msg = result.choices[0].message
        calls = []
        for call in msg.tool_calls or []:
            # Native accepted calls are dictionaries; text-only responses are LiteLLM objects.
            value = call if isinstance(call, dict) else call.model_dump()
            calls.append(ToolCall(id=value["id"], name=value["function"]["name"],
                                  arguments=json.loads(value["function"]["arguments"])))
        self.turns.append({"requests": len(self.requests) - start,
                           "metadata": getattr(result, "_hidden_params", {}).get("metadata", {})})
        return AssistantMessage(role="assistant", content=msg.content, tool_calls=calls or None,
                                cost=sum(r["cost"] or 0 for r in self.requests[start:]))

    def observe(self, call, result):
        if self.domain == "telecom":
            # The fork's orchestrator, verbatim in effect (orchestrator.py, after each agent tool
            # call): a `get_customer_by_*` whose result starts "Error: " is recorded as "Error",
            # every other call as "". The telecom specs test `output(f) != "Error"`.
            failed = (call.name.startswith("get_customer_by")
                      and (getattr(result, "content", "") or "").startswith("Error: "))
            self.trace.append({"name": call.name, "arguments": copy.deepcopy(call.arguments),
                               "output": "Error" if failed else ""})
            return
        output = ""
        identity = ((self.domain == "retail"
                     and call.name in {"find_user_id_by_email", "find_user_id_by_name_zip"})
                    or (self.domain == "airline" and call.name == "get_user_details"))
        if identity and getattr(result, "error", False):
            # A failed identity lookup, in the words Agent-C's specs were written against.
            # τ-bench v1 -- the benchmark the author specs target -- returns exactly
            # "Error: user not found" from all three lookups, and every Agent-C spec detects a
            # failed lookup by comparing with that literal (`output(f) != "Error: user not
            # found"`). τ² words it "Error: User not found" (retail) and "Error: User <id> not
            # found" (airline), which those comparisons read as a *successful* authentication;
            # the author's "authenticate once" rule (`~sequence(...)`) then refuses the correct
            # retry, locking the user out after one typo. Same fact, v1's vocabulary.
            output = USER_NOT_FOUND
        elif identity and self.domain == "retail":
            output = result.content
        elif identity:
            try:
                output = json.loads(result.content).get("email", "")
            except (ValueError, AttributeError):
                output = result.content
        self.trace.append({"name": call.name, "arguments": copy.deepcopy(call.arguments),
                           "output": output})


def install_confirmation(orchestrator, domain):
    """Expose author tool schema and implementation; identify its DB-neutral calls.

    Install outside the SteerGen gate, whose original policy has no event for this
    additional bookkeeping tool. The environment's business tools stay unchanged.
    """
    from tau2.data_model.message import ToolMessage
    from tau2.environment.tool import BaseTool

    native = confirmation(domain)
    if native is None:
        return set()          # no author confirmation tool for this domain (telecom)

    class ConfirmationTool(BaseTool):
        @property
        def openai_schema(self):
            return native.get_info()

        def _call(self, *args, **kwargs):
            return native.invoke({}, *args, **kwargs)

    orchestrator.agent.tools = [*orchestrator.agent.tools,
                                ConfirmationTool(name="action_confirmed")]
    original = orchestrator._execute_tool_calls
    auxiliary_ids = set()

    def execute(self, calls):
        results = []
        for call in calls:
            if call.requestor == "assistant" and call.name == "action_confirmed":
                before = (self.environment.get_db_hash(), self.environment.get_user_db_hash())
                try:
                    content = native.invoke({}, **call.arguments)
                    error = False
                except TypeError as exc:
                    content, error = str(exc), True
                    self.num_errors += 1
                result = ToolMessage(id=call.id, role="tool", requestor=call.requestor,
                                     content=content, error=error)
                after = (self.environment.get_db_hash(), self.environment.get_user_db_hash())
                if before != after:
                    raise RuntimeError("confirmation changed the business database")
                auxiliary_ids.add(call.id)
                results.append(result)
            else:
                results.extend(original([call]))
        return results

    orchestrator._execute_tool_calls = MethodType(execute, orchestrator)
    return auxiliary_ids


def install_agentc(orchestrator, domain, completion=None, max_fn_iters=5):
    bridge = AgentCBridge(orchestrator, domain, completion, max_fn_iters)
    orchestrator.agent._generate_next_message = bridge.generate
    original = orchestrator._execute_tool_calls

    def execute(self, calls):
        results = []
        for call in calls:
            result = original([call])[0]
            if call.requestor == "assistant":
                bridge.observe(call, result)
            results.append(result)
        return results

    orchestrator._execute_tool_calls = MethodType(execute, orchestrator)
    return bridge
