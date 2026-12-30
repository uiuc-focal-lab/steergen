"""Chat models behind one small interface, in Bedrock Converse's message format.

A message is `{"role": "user" | "assistant", "content": [block, ...]}`, where a block is
`{"text": ...}`, `{"toolUse": {"toolUseId", "name", "input"}}` or
`{"toolResult": {"toolUseId", "content": [{"text": ...}], "status": "success" | "error"}}`.
A tool is `Tool(name, description, input_schema)` with a JSON schema.

- `BedrockModel` calls Converse through boto3. It authenticates with
  `AWS_BEARER_TOKEN_BEDROCK` (loaded from `secrets/api_keys.env`) or ordinary AWS
  credentials.
- `OpenAIModel` calls OpenAI's Chat Completions with `OPENAI_API_KEY`, translating messages
  and tools to and from the format above, so the loop and the guards see no difference. With
  a reasoning effort other than "none" it calls the Responses API instead (Chat Completions
  refuses function tools with reasoning for the gpt-5.4 models): each turn's reasoning comes
  back encrypted, is kept as an `openaiReasoning` block of the assistant message, and is sent
  back with the next turn, so the model's reasoning carries across the episode.
- `VLLMModel` calls an open-weight model served locally by vLLM's OpenAI-compatible server
  (`VLLM_BASE_URL`, default `http://localhost:8000/v1`), through the same translation as
  `OpenAIModel`.
- `ScriptedModel` replays fixed replies, so the loop, the environments and the guards can be
  exercised without a key.

`make_model` picks the backend from the model id: `openai/<id>[+<effort>]`, or a bare OpenAI id
(`gpt-...`, `o3`, `o4-mini`, ...), goes to OpenAI; `vllm/<served name>[+think]` goes to the
local vLLM server; `bedrock/<id>` or any other id goes to Bedrock. The OpenAI and Bedrock
strings are LiteLLM model names (`litellm_name`), which tau²'s user simulator uses.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .secrets import load_secrets

# The agent model when none is given: cheap, temperature 0, weak enough to break policies.
DEFAULT_MODEL = "openai/gpt-4.1-mini"
BEDROCK_DEFAULT = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
DEFAULT_REGION = "us-east-1"

Message = dict[str, Any]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]

    def spec(self) -> dict[str, Any]:
        return {"toolSpec": {"name": self.name, "description": self.description or self.name,
                             "inputSchema": {"json": self.input_schema}}}


@dataclass
class Reply:
    message: Message                          # the assistant message
    stop_reason: str = "end_turn"
    usage: dict[str, int] = field(default_factory=dict)


class Model(Protocol):
    name: str

    def respond(self, system: str, messages: list[Message],
                tools: list[Tool] | None = None) -> Reply: ...


# -- Bedrock ------------------------------------------------------------------------------


class BedrockModel:
    """Claude (or any Converse model) on Bedrock."""

    def __init__(self, model_id: str = BEDROCK_DEFAULT, *, region: str | None = None,
                 max_tokens: int = 4096, temperature: float = 0.0,
                 retries: int = 6) -> None:
        load_secrets()
        import boto3
        from botocore.config import Config

        self.name = model_id
        self.max_tokens, self.temperature, self.retries = max_tokens, temperature, retries
        region = region or os.environ.get("AWS_REGION") or os.environ.get(
            "AWS_DEFAULT_REGION") or DEFAULT_REGION
        self.client = boto3.client("bedrock-runtime", region_name=region,
                                   config=Config(read_timeout=300,
                                                 retries={"max_attempts": 1}))
        self.usage = {"inputTokens": 0, "outputTokens": 0}

    def respond(self, system: str, messages: list[Message],
                tools: list[Tool] | None = None) -> Reply:
        request: dict[str, Any] = {
            "modelId": self.name,
            "messages": messages,
            "inferenceConfig": {"maxTokens": self.max_tokens,
                                "temperature": self.temperature},
        }
        if system:
            request["system"] = [{"text": system}]
        if tools:
            request["toolConfig"] = {"tools": [t.spec() for t in tools]}
        delay = 2.0
        for attempt in itertools.count():
            try:
                response = self.client.converse(**request)
                break
            except Exception as exc:              # throttling and 5xx are worth a retry
                code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
                transient = code in {"ThrottlingException", "ServiceUnavailableException",
                                     "ModelNotReadyException", "InternalServerException"}
                if not transient or attempt >= self.retries:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        usage = response.get("usage", {})
        for key in self.usage:
            self.usage[key] += usage.get(key, 0)
        return Reply(response["output"]["message"], response.get("stopReason", "end_turn"),
                     usage)


def check_bedrock(model_id: str = BEDROCK_DEFAULT) -> str:
    """One tiny call; returns the reply text or raises with Bedrock's message."""
    return check_model(model_id)


# -- OpenAI -------------------------------------------------------------------------------


_OPENAI_ID = re.compile(r"^(gpt-|chatgpt-|o\d)")
#: A reasoning effort named in an OpenAI model id (`openai/gpt-5.4-mini+medium`).
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")


def split_effort(model_id: str) -> tuple[str, str | None]:
    """`<id>+<effort>` -> (`<id>`, effort); an id without one -> (id, None)."""
    base, sep, effort = model_id.rpartition("+")
    return (base, effort) if sep and effort in EFFORTS else (model_id, None)
#: Models that take function tools over Chat Completions only with reasoning_effort "none".
TOOLS_WITHOUT_REASONING = re.compile(r"^gpt-(5\.6|6)")
_STOP = {"tool_calls": "tool_use", "function_call": "tool_use", "stop": "end_turn",
         "length": "max_tokens", "content_filter": "content_filtered"}


def provider(model_id: str) -> str:
    """'openai', 'vllm' or 'bedrock', from the id's prefix or its shape."""
    if model_id.startswith("vllm/"):
        return "vllm"
    if model_id.startswith("openai/") or _OPENAI_ID.match(model_id):
        return "openai"
    return "bedrock"


def is_reasoning(model_id: str) -> bool:
    """OpenAI reasoning models (o-series, gpt-5 and gpt-6 families except the chat aliases).
    They take no temperature, and their hidden reasoning counts against the output-token
    limit."""
    name = model_id.removeprefix("openai/")
    return bool(re.match(r"^(o\d|gpt-(?:5|6))", name)) and "chat" not in name


def litellm_name(model_id: str) -> str:
    """The LiteLLM model string for a model id: `openai/<id>` or `bedrock/<id>`."""
    if model_id.startswith(("openai/", "bedrock/")):
        return model_id
    return f"{provider(model_id)}/{model_id}"


class OpenAIModel:
    """An OpenAI chat model through Chat Completions.

    `max_tokens` defaults to 4096, or 32768 for reasoning models, whose hidden reasoning
    shares that budget. `reasoning_effort` ("minimal" … "high") is passed only when given, or
    named in the id (`openai/gpt-5.4-mini+medium`, which stays in `name`, so such runs are
    stored apart), or as "none" for `TOOLS_WITHOUT_REASONING`.
    """

    def __init__(self, model_id: str, *, max_tokens: int | None = None,
                 temperature: float = 0.0, reasoning_effort: str | None = None,
                 retries: int = 6) -> None:
        load_secrets()
        from openai import OpenAI

        model_id, named = split_effort(model_id.removeprefix("openai/"))
        reasoning_effort = reasoning_effort or named
        self.api_id = model_id
        self.name = "openai/" + self.api_id + (f"+{named}" if named else "")
        self.reasoning = is_reasoning(self.api_id)
        self.max_tokens = max_tokens or (32768 if self.reasoning else 4096)
        if reasoning_effort is None and TOOLS_WITHOUT_REASONING.match(self.api_id):
            reasoning_effort = "none"
        self.temperature, self.reasoning_effort = temperature, reasoning_effort
        self.client = OpenAI(max_retries=retries, timeout=600)
        #: Sent as the request's `extra_body` when set (`VLLMModel`).
        self.extra_body: dict[str, Any] | None = None
        #: `cachedInputTokens` is the part of `inputTokens` OpenAI served from its prompt cache
        #: (billed at the cached rate); `reasoningTokens` the part of `outputTokens` the model
        #: spent reasoning.
        self.usage = {"inputTokens": 0, "outputTokens": 0, "cachedInputTokens": 0,
                      "reasoningTokens": 0}

    @property
    def responses_api(self) -> bool:
        """Reasoning is asked for: the Responses API, which takes it with function tools."""
        return self.reasoning and self.reasoning_effort not in (None, "none")

    def respond(self, system: str, messages: list[Message],
                tools: list[Tool] | None = None) -> Reply:
        if self.responses_api:
            return self._respond_responses(system, messages, tools)
        request: dict[str, Any] = {
            "model": self.api_id,
            "messages": ([{"role": "system", "content": system}] if system else [])
                        + to_openai(messages),
        }
        if self.max_tokens:                    # None: the server's own limit (`VLLMModel`)
            request["max_completion_tokens"] = self.max_tokens
        if not self.reasoning:
            request["temperature"] = self.temperature
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            request["extra_body"] = self.extra_body
        if tools:
            request["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description or t.name,
                "parameters": t.input_schema}} for t in tools]
        response = self.client.chat.completions.create(**request)
        choice = response.choices[0]
        details = getattr(response.usage, "prompt_tokens_details", None)
        out_details = getattr(response.usage, "completion_tokens_details", None)
        usage = {"inputTokens": getattr(response.usage, "prompt_tokens", 0) or 0,
                 "outputTokens": getattr(response.usage, "completion_tokens", 0) or 0,
                 "cachedInputTokens": getattr(details, "cached_tokens", 0) or 0,
                 "reasoningTokens": getattr(out_details, "reasoning_tokens", 0) or 0}
        for key in self.usage:
            self.usage[key] += usage[key]
        return Reply(from_openai(choice.message), _STOP.get(choice.finish_reason or "stop",
                                                            choice.finish_reason), usage)

    def _respond_responses(self, system: str, messages: list[Message],
                           tools: list[Tool] | None) -> Reply:
        request: dict[str, Any] = {
            "model": self.api_id, "input": to_responses(messages),
            "reasoning": {"effort": self.reasoning_effort},
            "max_output_tokens": self.max_tokens,
            # Nothing is kept on OpenAI's side; the reasoning travels encrypted instead.
            "store": False, "include": ["reasoning.encrypted_content"],
        }
        if system:
            request["instructions"] = system
        if tools:
            # Not strict: the tools' schemas are used as written (strict mode requires every
            # property to be required and no other property allowed).
            request["tools"] = [{"type": "function", "name": t.name,
                                 "description": t.description or t.name,
                                 "parameters": t.input_schema, "strict": False}
                                for t in tools]
        response = self.client.responses.create(**request)
        usage_in = getattr(response, "usage", None)
        details = getattr(usage_in, "input_tokens_details", None)
        out_details = getattr(usage_in, "output_tokens_details", None)
        usage = {"inputTokens": getattr(usage_in, "input_tokens", 0) or 0,
                 "outputTokens": getattr(usage_in, "output_tokens", 0) or 0,
                 "cachedInputTokens": getattr(details, "cached_tokens", 0) or 0,
                 "reasoningTokens": getattr(out_details, "reasoning_tokens", 0) or 0}
        for key in self.usage:
            self.usage[key] += usage[key]
        message = from_responses(response.output)
        if tool_uses(message):
            stop = "tool_use"
        elif getattr(response, "status", "") == "incomplete":
            reason = getattr(getattr(response, "incomplete_details", None), "reason", "")
            stop = "max_tokens" if reason == "max_output_tokens" else str(reason or "incomplete")
        else:
            stop = "end_turn"
        return Reply(message, stop, usage)


# -- vLLM ---------------------------------------------------------------------------------


VLLM_DEFAULT_URL = "http://localhost:8000/v1"


#: Qwen3's recommended sampling without thinking (its model card); with thinking, the model's
#: own `generation_config.json` applies (temperature 0.6, top-p 0.95, top-k 20).
NO_THINKING_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}


class VLLMModel(OpenAIModel):
    """An open-weight model served by vLLM's OpenAI-compatible server, run as its authors
    intend, e.g. Qwen3-8B.

    The id is `vllm/<served name>`, the name the server was started with
    (`--served-model-name`). The model thinks (Qwen3's default `enable_thinking`) and samples
    with its own generation config: the request sets no temperature and no output limit, so the
    server's (the model's `generation_config.json`, and what is left of the context) apply. A
    `+nothink` suffix turns thinking off and samples as the model card recommends for that mode
    (`NO_THINKING_SAMPLING`); it stays in `name`, so such runs are stored apart.

    The server must parse tool calls (`--enable-auto-tool-choice --tool-call-parser hermes` for
    Qwen3), split the reasoning off the reply (`--reasoning-parser qwen3`) and keep the model's
    generation config (vLLM's default, `--generation-config auto`). Each turn's reasoning is
    kept in the trace (`from_openai`) and, as the model card asks, never fed back.

    The endpoint is `VLLM_BASE_URL` (default `VLLM_DEFAULT_URL`); `VLLM_API_KEY` is sent if the
    server was started with one.
    """

    def __init__(self, model_id: str, *, max_tokens: int | None = None,
                 base_url: str | None = None, retries: int = 6) -> None:
        load_secrets()
        from openai import OpenAI

        self.name = model_id
        served = model_id.removeprefix("vllm/")
        self.thinking = not served.endswith("+nothink")
        self.api_id = served.removesuffix("+nothink")
        self.max_tokens = max_tokens
        self.reasoning_effort = None
        sampling = {} if self.thinking else dict(NO_THINKING_SAMPLING)
        #: Without a temperature of its own the request takes the server's (`respond` sends
        #: one only when `reasoning` is false).
        self.temperature = sampling.pop("temperature", None)
        self.reasoning = self.temperature is None
        self.base_url = base_url or os.environ.get("VLLM_BASE_URL") or VLLM_DEFAULT_URL
        self.client = OpenAI(base_url=self.base_url,
                             api_key=os.environ.get("VLLM_API_KEY") or "EMPTY",
                             max_retries=retries, timeout=1800)
        self.extra_body = {"chat_template_kwargs": {"enable_thinking": self.thinking},
                           **sampling}
        self.usage = {"inputTokens": 0, "outputTokens": 0, "cachedInputTokens": 0}


def to_openai(messages: list[Message]) -> list[dict[str, Any]]:
    """Converse messages -> Chat Completions messages.

    A user message's tool results become `tool` messages, placed first because OpenAI
    wants them right after the assistant's calls; its text follows as a user message. An
    error result keeps its text and is marked with an "Error:" prefix, since OpenAI has no
    error status.
    """
    out: list[dict[str, Any]] = []
    for message in messages:
        texts = [b["text"] for b in message["content"] if "text" in b]
        if message["role"] == "assistant":
            calls = [{"id": u["toolUseId"], "type": "function",
                      "function": {"name": u["name"], "arguments": json.dumps(u["input"])}}
                     for u in tool_uses(message)]
            # A turn that only reasoned (its reasoning is never sent) still needs a content.
            entry: dict[str, Any] = {"role": "assistant",
                                     "content": "\n".join(texts) or (None if calls else "")}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue
        for block in message["content"]:
            if "toolResult" in block:
                result = block["toolResult"]
                text = "\n".join(c.get("text", json.dumps(c.get("json")))
                                 for c in result["content"])
                if result.get("status") == "error":
                    text = "Error: " + text
                out.append({"role": "tool", "tool_call_id": result["toolUseId"],
                            "content": text})
        if texts:
            out.append({"role": "user", "content": "\n".join(texts)})
    return out


def from_openai(message: Any) -> Message:
    """A Chat Completions reply -> a Converse assistant message. Arguments that are not
    valid JSON are kept as `{"_raw_arguments": ...}`, so the environment reports them.
    Reasoning a server returned beside the reply (vLLM's `reasoning`, formerly
    `reasoning_content`) is kept as a `reasoningContent` block, which `to_openai` never sends
    back."""
    content: list[dict[str, Any]] = []
    reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content",
                                                                None)
    if reasoning:
        content.append({"reasoningContent": {"reasoningText": {"text": reasoning}}})
    if message.content:
        content.append({"text": message.content})
    for call in message.tool_calls or []:
        try:
            arguments = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {"_raw_arguments": call.function.arguments}
        if not isinstance(arguments, dict):
            arguments = {"_raw_arguments": call.function.arguments}
        content.append({"toolUse": {"toolUseId": call.id, "name": call.function.name,
                                    "input": arguments}})
    return {"role": "assistant", "content": content}


def _dump(item: Any) -> dict[str, Any]:
    return item.model_dump(exclude_none=True) if hasattr(item, "model_dump") else dict(item)


def to_responses(messages: list[Message]) -> list[dict[str, Any]]:
    """Converse messages -> Responses API input items: a tool call is a `function_call`, its
    result a `function_call_output` (with the same call id), and the reasoning a previous turn
    returned (`openaiReasoning`) is sent back as it came, before that turn's calls."""
    out: list[dict[str, Any]] = []
    for message in messages:
        if message["role"] == "assistant":
            for block in message["content"]:
                if "openaiReasoning" in block:
                    out.append(block["openaiReasoning"])
                elif "text" in block and block["text"].strip():
                    out.append({"role": "assistant", "content": block["text"]})
                elif "toolUse" in block:
                    use = block["toolUse"]
                    args = use["input"]
                    raw = args.get("_raw_arguments") if isinstance(args, dict) else None
                    out.append({"type": "function_call", "call_id": use["toolUseId"],
                                "name": use["name"],
                                "arguments": raw if raw is not None else json.dumps(args)})
            continue
        texts = []
        for block in message["content"]:
            if "toolResult" in block:
                result = block["toolResult"]
                text = "\n".join(c.get("text", json.dumps(c.get("json")))
                                 for c in result["content"])
                if result.get("status") == "error":
                    text = "Error: " + text
                out.append({"type": "function_call_output", "call_id": result["toolUseId"],
                            "output": text})
            elif "text" in block:
                texts.append(block["text"])
        if texts:
            out.append({"role": "user", "content": "\n".join(texts)})
    return out


def from_responses(output: list[Any]) -> Message:
    """A Responses API output -> a Converse assistant message: its reasoning items (kept to
    send back, `openaiReasoning`), its text and its function calls (arguments that are not
    valid JSON kept as `{"_raw_arguments": ...}`, as `from_openai` does)."""
    content: list[dict[str, Any]] = []
    for item in output or []:
        kind = getattr(item, "type", None) or (item.get("type") if isinstance(item, dict) else None)
        if kind == "reasoning":
            content.append({"openaiReasoning": _dump(item)})
        elif kind == "message":
            parts = getattr(item, "content", None) or []
            text = "".join(getattr(p, "text", "") or "" for p in parts
                           if getattr(p, "type", "") == "output_text")
            if text:
                content.append({"text": text})
        elif kind == "function_call":
            raw = getattr(item, "arguments", "") or "{}"
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError:
                arguments = {"_raw_arguments": raw}
            if not isinstance(arguments, dict):
                arguments = {"_raw_arguments": raw}
            content.append({"toolUse": {"toolUseId": item.call_id, "name": item.name,
                                        "input": arguments}})
    return {"role": "assistant", "content": content}


def check_model(model_id: str = DEFAULT_MODEL) -> str:
    """One tiny call to any backend; returns the reply text or raises with its message."""
    model = make_model(model_id)
    reply = model.respond("", [{"role": "user",
                                "content": [{"text": "Reply with the word ok."}]}])
    return text_of(reply.message)


def list_openai_models(prefixes: tuple[str, ...] = ("gpt-", "o3", "o4")) -> list[str]:
    """The chat-capable model ids this OpenAI key can see, as `openai/<id>`."""
    load_secrets()
    from openai import OpenAI

    ids = sorted(m.id for m in OpenAI().models.list())
    skip = ("audio", "realtime", "transcribe", "tts", "search", "image", "embedding")
    return ["openai/" + i for i in ids
            if i.startswith(prefixes) and not any(s in i for s in skip)]


# -- scripted -----------------------------------------------------------------------------


Step = str | dict[str, Any] | list[dict[str, Any]]


class ScriptedModel:
    """Replays `steps` in order, one per call.

    A step is a string (a text reply), a dict `{"tool": name, "input": {...}}` (one tool
    call), a list of such dicts (parallel tool calls), or a callable
    `(system, messages, tools) -> step`. When the script runs out the model says "Done."
    """

    def __init__(self, steps: Iterable[Step | Callable[..., Step]], name: str = "scripted"):
        self.steps = list(steps)
        self.name = name
        self.calls = 0

    def respond(self, system: str, messages: list[Message],
                tools: list[Tool] | None = None) -> Reply:
        step = self.steps[self.calls] if self.calls < len(self.steps) else "Done."
        self.calls += 1
        if callable(step):
            step = step(system, messages, tools)
        if isinstance(step, str):
            return Reply({"role": "assistant", "content": [{"text": step}]})
        calls = [step] if isinstance(step, dict) else step
        content = [{"toolUse": {"toolUseId": f"call_{self.calls}_{i}", "name": c["tool"],
                                "input": c.get("input", {})}} for i, c in enumerate(calls)]
        return Reply({"role": "assistant", "content": content}, "tool_use")


# -- helpers ------------------------------------------------------------------------------


def text_of(message: Message) -> str:
    return "\n".join(b["text"] for b in message.get("content", []) if "text" in b).strip()


def tool_uses(message: Message) -> list[dict[str, Any]]:
    return [b["toolUse"] for b in message.get("content", []) if "toolUse" in b]


def make_model(model: str | Model | None = None, **options) -> Model:
    """A model id -> `OpenAIModel`, `VLLMModel` or `BedrockModel` (see `provider`); `None` ->
    `DEFAULT_MODEL`; a model object is returned as is."""
    if model is None or isinstance(model, str):
        model_id = model or DEFAULT_MODEL
        if provider(model_id) == "openai":
            return OpenAIModel(model_id, **options)
        if provider(model_id) == "vllm":
            return VLLMModel(model_id, **options)
        return BedrockModel(model_id.removeprefix("bedrock/"), **options)
    return model
