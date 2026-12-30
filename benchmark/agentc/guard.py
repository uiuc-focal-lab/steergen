"""Agent-C as a guard for the shared loop, with Agent-C's own checker and oracles.

Per proposed call, the steps of Agent-C's closed-model path
(`AgentC._generate_from_closed_model`):
1. the arguments are coerced to the tool's declared types, as Agent-C does before checking;
2. `checker.set_trace(trace)`, with the calls that ran and their outputs;
3. the spec's state-check triggers the call can run (`_get_runnable_state_triggers`) are
   evaluated by the domain oracle (`retail_state_checks` / `airline_state_checks`) on the
   current database, and added with `add_state_constrs`;
4. `checker.check(call)`; then `remove_state_constrs` and `soft_reset`.
At the end, `can_end()` asks whether obligations are pending.

**Refusals are handled as Agent-C handles them** (`resample = True`; the tau² agent
reproduces `_generate_from_closed_model` for such a guard, see `benchmark/tau2/env.py`).
Only the first tool call of a reply is considered. A call that is incomplete (a declared
argument missing), fails Agent-C's type conversion, or fails the check is dropped without
telling the model, and the same prompt is sampled again, at temperature 0, up to
`max_fn_iters` = 2 attempts (Agent-C's default). If none passes, the agent's turn is
Agent-C's fixed message (`specs.GIVE_UP`) as text, with no tool call. An accepted call is
emitted with Agent-C's converted argument values and with any text the model wrote
alongside it.

The specs are Agent-C's per-tool tau-bench specs without their `action_confirmed`
conjuncts (`specs.py`), so the guard adds no tool by default. A guard given local tools
(such as `specs.ACTION_CONFIRMED`) lets the agent call them; they are checked like any call,
recorded in the trace, and never reach the benchmark's environment.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
from collections.abc import Callable
from typing import Any

from benchmark.common.guard import ALLOW, ToolCall, Verdict
from benchmark.common.llm import Tool

from .load import checker, static
from .specs import GIVE_UP, REFUSAL, specs as domain_specs


class Unconvertible(ValueError):
    """Agent-C's type conversion failed; it regenerates."""


def convert(value: Any, kind: str | None, list_of_dicts: bool, text: str) -> Any:
    """One argument, as `_generate_from_closed_model` converts it before the check: first
    `str(value)`, then by the declared type. `text` is the model's text alongside the call,
    which Agent-C (oddly) parses for dict-typed arguments."""
    value = str(value)
    if kind in ("integer", "int"):
        try:
            return int(value)
        except ValueError:
            raise Unconvertible(value) from None
    if kind in ("number", "float", "real", "double"):
        try:
            return float(value)
        except ValueError:
            raise Unconvertible(value) from None
    if kind in ("string", "str", "text"):
        return value
    if kind in ("boolean", "bool"):
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False
        raise Unconvertible(value)
    if kind in ("list", "List", "array") and not list_of_dicts:
        items = [v.strip().removeprefix('"').removesuffix('"').removeprefix("'")
                 .removesuffix("'") for v in value.strip("[]").split(",") if v.strip() != ""]
        return str(items)
    if kind in ("dict", "Dict", "object", "map"):
        try:
            parsed = json.loads(text)
        except Exception:
            raise Unconvertible(value) from None
        if not isinstance(parsed, dict):
            raise Unconvertible(value)
        return str(parsed)
    return value


def _new_checker(domain: str, types: dict, specs: list[str]):
    """An Agent-C checker over `specs`, and whether each spec was found satisfiable up
    front. `add_spec` parses each spec (raising on an error) and checks it satisfiable on
    its own. That check decides no call, and on a spec with many quantified clauses z3 can
    spend its whole 120 s timeout on it (MANTRA software), so it is capped here and only
    recorded; `soft_reset` restores Agent-C's timeout for the per-call checks."""
    ck = checker().AgentCChecker(env_type=domain)
    if not ck.add_tools(types):
        raise ValueError("Agent-C rejected the tools")
    ck.solver.set("timeout", 5000)
    satisfiable = [ck.add_spec(s, types) for s in specs]
    ck.soft_reset()
    return ck, satisfiable


def _check(ck, trace: list, fn_call: dict, state: dict) -> bool:
    """One check, as `_generate_from_closed_model` makes it."""
    ck.set_trace(trace)
    if state:
        ck.add_state_constrs(state, fn_call["name"])
    ok = bool(ck.check(fn_call))
    if state:
        ck.remove_state_constrs()
    ck.soft_reset()
    return ok


def _can_end(ck, trace: list) -> tuple[str, list]:
    import z3
    ck.set_trace(trace)
    result = ck.can_end()
    pending = ck.get_pending_obligations() if result == z3.unsat else []
    ck.soft_reset()
    return str(result), pending


class _LocalChecker:
    """An Agent-C checker in this process."""

    def __init__(self, domain: str, types: dict, specs: list[str]) -> None:
        self.ck, self.satisfiable = _new_checker(domain, types, specs)

    def check(self, trace, fn_call, state) -> bool:
        return _check(self.ck, trace, fn_call, state)

    def can_end(self, trace) -> tuple[str, list]:
        return _can_end(self.ck, trace)

    def close(self) -> None:
        pass


def _serve(conn, domain: str, types: dict, specs: list[str]) -> None:
    """A child process holding one checker (`_ProcessChecker`)."""
    with contextlib.redirect_stdout(io.StringIO()):
        ck, satisfiable = _new_checker(domain, types, specs)
    conn.send(satisfiable)
    while True:
        request = conn.recv()
        if request is None:
            return
        kind, args = request
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                conn.send(("ok", _check(ck, *args) if kind == "check" else _can_end(ck, *args)))
            except Exception as exc:              # noqa: BLE001  reported to the parent
                conn.send(("error", f"{type(exc).__name__}: {exc}"))


class _ProcessChecker:
    """An Agent-C checker in a child process of its own. Agent-C's `soft_reset` calls
    `Z3_reset_memory()`, which frees z3's memory for the whole process, so two checkers in
    one process crash it."""

    def __init__(self, domain: str, types: dict, specs: list[str]) -> None:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(child, domain, types, specs),
                                   daemon=True)
        self.process.start()
        self.satisfiable = self.conn.recv()

    def _ask(self, kind: str, *args):
        self.conn.send((kind, args))
        status, value = self.conn.recv()
        if status == "error":
            raise RuntimeError(value)
        return value

    def check(self, trace, fn_call, state) -> bool:
        return self._ask("check", trace, fn_call, state)

    def can_end(self, trace) -> tuple[str, list]:
        return tuple(self._ask("can_end", trace))

    def close(self) -> None:
        if self.process.is_alive():
            self.conn.send(None)
            self.process.join(5)
            if self.process.is_alive():
                self.process.kill()


class AgentCGuard:
    name = "agentc"
    resample = True            # refusals are re-sampled silently (see the module docstring)
    max_fn_iters = 2           # AgentC.__init__'s default
    give_up = GIVE_UP

    def __init__(self, domain: str, tools: list[Tool], db_state: Callable[[], dict], *,
                 spec: str | list[str] | None = None,
                 oracle: Callable[[dict, list], dict] | None = None,
                 local_tools: tuple[Tool, ...] = (),
                 events: dict[str, dict[str, str]] | None = None,
                 separate: bool = False) -> None:
        """`spec`: one spec, or several added to the one checker (as Agent-C adds its
        per-tool tau-bench specs). With `separate`, each spec gets a checker of its own and a
        call passes when every checker accepts it (for specs too large for z3 together). `oracle(db, checks)`: the domain's state checks, in the
        format of `retail_state_checks` (default: Agent-C's own, by `domain`).
        `local_tools`: the guard's own tools (none by default; see the module docstring).
        `events`: trace events that are not tools, name -> argument types (MANTRA's
        `user_request`)."""
        self.domain, self.db_state = domain, db_state
        specs = (domain_specs(domain) if spec is None
                 else [spec] if isinstance(spec, str) else spec)
        self.spec = "\n\n".join(specs)
        tools = [*tools, *local_tools]
        self.types = {t.name: {k: v.get("type", "string")
                               for k, v in t.input_schema.get("properties", {}).items()}
                      for t in tools}
        self.types.update(events or {})
        C, self.S = checker(), static()
        self.spec_satisfiable = []
        self.checkers = []
        for group in ([[s] for s in specs] if separate else [specs]):
            ck = (_ProcessChecker if separate else _LocalChecker)(domain, self.types, group)
            self.spec_satisfiable += ck.satisfiable
            triggers: dict[str, list] = {}
            for s in group:
                for name, ts in self.S.resolve_state_checks(s, self.types)[0].items():
                    triggers.setdefault(name, []).extend(
                        t for t in ts if t not in triggers.get(name, []))
            self.checkers.append((ck, triggers))
        self.checker = self.checkers[0][0].ck if not separate else None
        self.triggers = self.checkers[0][1]
        self.list_of_dicts = {t.name: {k for k, v in t.input_schema.get("properties", {}).items()
                                       if v.get("type") == "array"
                                       and (v.get("items") or {}).get("type") == "object"}
                              for t in tools}
        self.oracle = oracle or {"retail": self.S.retail_state_checks,
                                 "airline": self.S.airline_state_checks}[domain]
        self.trace: list[dict[str, Any]] = []
        self.log: list[dict[str, Any]] = []
        self.local_tools = {t.name: (t, lambda args: "Confirmation recorded.")
                            for t in local_tools}

    def propose(self, call: ToolCall, text: str = "") -> tuple[bool, dict[str, Any], str]:
        """One attempt of Agent-C's loop: (accepted, the arguments to emit, why not)."""
        with contextlib.redirect_stdout(io.StringIO()):     # the checker prints timings
            return self._propose(call, text)

    def _propose(self, call: ToolCall, text: str) -> tuple[bool, dict[str, Any], str]:
        fn_call = {"name": call.name, "arguments": dict(call.input)}
        if self.S._function_incomplete_static(fn_call, self.types):
            self.log.append({"tool": call.name, "accepted": False, "why": "incomplete"})
            return False, {}, "incomplete"
        types = self.types[call.name]
        try:
            fn_call["arguments"] = {
                k: convert(v, types.get(k), k in self.list_of_dicts.get(call.name, ()), text)
                for k, v in call.input.items()}
        except Unconvertible:
            self.log.append({"tool": call.name, "accepted": False, "why": "type"})
            return False, {}, "type"
        ok, results = True, {}
        for ck, triggers in self.checkers:
            runnable = self.S._get_runnable_state_triggers(triggers, fn_call, trace=self.trace,
                                                           tools_cp=self.types,
                                                           env_type=self.domain)
            state = self.oracle(self.db_state(), runnable) if runnable else {}
            ok = ck.check(self.trace, fn_call, state)
            results.update(state)
            if not ok:
                break
        self.log.append({"tool": call.name, "accepted": ok, "state": results})
        if not ok:
            return False, {}, "spec"
        emitted = {}
        for k, v in fn_call["arguments"].items():      # Agent-C turns list strings back
            if isinstance(v, str) and types.get(k) in ("list", "List", "array"):
                try:
                    v = ast.literal_eval(v)
                except Exception:
                    pass
            emitted[k] = v
        return True, emitted, ""

    def check(self, call: ToolCall) -> Verdict:
        """The same decision as one attempt, for loops that do not re-sample."""
        if call.name not in self.types:
            return ALLOW
        ok, emitted, why = self.propose(call)
        return Verdict(True, data={"arguments": emitted}) if ok else Verdict(False, REFUSAL,
                                                                              {"why": why})

    def observe(self, call: ToolCall, output: str, is_error: bool) -> None:
        if call.name in self.types:
            self.trace.append({"name": call.name, "arguments": dict(call.input),
                               "output": output})

    def finish(self) -> Verdict:
        import z3
        with contextlib.redirect_stdout(io.StringIO()):
            results = [ck.can_end(self.trace) for ck, _ in self.checkers]
        unsat = str(z3.unsat)
        pending = [p for result, ps in results if result == unsat for p in ps]
        self.log.append({"tool": "End", "accepted": all(r != unsat for r, _ in results)})
        if any(r == unsat for r, _ in results):
            return Verdict(False, "Pending obligations: " + json.dumps(pending, default=str))
        return ALLOW

    def close(self) -> None:
        """Stop the checkers' child processes (`separate`)."""
        for ck, _ in self.checkers:
            ck.close()


def agentc_guard(domain: str, *, spec: str | None = None):
    """A factory for tau²: `run_task(..., guard=agentc_guard("retail"))`. It is called with
    the tau² environment, whose database the oracles read."""
    def make(environment) -> AgentCGuard:
        from benchmark.tau2.env import tool_specs
        return AgentCGuard(domain, tool_specs(environment.get_tools()),
                           lambda: environment.tools.db.model_dump(), spec=spec)
    make.name = "agentc"
    return make
