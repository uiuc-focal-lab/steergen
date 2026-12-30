"""F6 — explanations as strategies: "can `a` be accepted within k agent calls, whatever the
environment answers", and the plan that does it.

Game mode (`response c -> r1 | ...`) makes a completion a *tree*: the agent picks its calls,
the environment picks every answer. The question is the bounded attractor

    Obj_0[a]     = "calling a now is accepted"           (a's move, then the plain game)
    Obj_{j+1}[a] = Obj_j[a]  ∨  OR_{agent c ≠ a} ∃args. Step_c ∧ Env_j[c]
    Env_j[c]     = every answer r of c, with any values, lands where Obj_j[a] holds

and it is already tabulated: `Obj_j[a]` at policy state q is the game objective table of
`WithinK(@a, j)` entered at q, and `Env_j[c]` its environment table `E[c]` (k counts agent
calls only, so an answer is free). Nothing here recomputes a table; the tables say *whether*,
this module says *how*.

**The tree.** An agent node holds a context Γ — the conjunction of every move formula on the
path from the (concrete) root, so its free constants are the values chosen or returned so far
— and keeps the invariant Γ ⊨ Obj_j at its state. It answers with a *decision list*: candidate
moves m in order (calling `a` itself first, then the other calls), each with its region

    R_m = ∃ (m's own locals and newly bound registers). Step_m ∧ onward_m

closed by elimination (`reduce.eliminate`), emitted while Γ ∧ ¬(earlier regions) is still
satisfiable. A node whose regions do not cover Γ is marked `uncovered` (the tables promise it
never is; a test holds the builder to it). After a call with a response, an environment node
branches on every answer `(r, letter, mask)` satisfiable under the path: these branches are
exhaustive by construction, so "whatever the environment does" is checked, not assumed.

The agent's arguments may depend on what earlier answers returned (∀ answers ∃ arguments), so
a choice is a *constraint* (its formula), shown with one example; at the root, where nothing
is unknown, the example is the agent's concrete call.

Depth and node caps cut the tree; a cut node is `truncated` and still certified by the
table entry (Γ ⊨ Obj_j). `max_depth=1` is the online "first move" answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import z3

from ..core import theory_ast as T
from ..core.ports import EXTEND
from ..core.events import RawEvent, Value
from ..offlineProcessor.baseline import WITNESS_ID, _canon
from ..offlineProcessor.game_coreach import split_events
from ..offlineProcessor.reduce import Reduction, eliminate
from ..offlineProcessor.table import CoReachTable
from ..onlineProcessor.concrete_step import concrete_step
from ..onlineProcessor.slice_state import SliceState
from .search import Budget, Move, Stepper, offered


# --- the tree --------------------------------------------------------------------------


@dataclass
class Answer:
    """One way the environment can answer: result `move.action` with that letter and mask."""

    move: Move
    tag: str
    formula: z3.BoolRef
    example: RawEvent | None
    next: AgentNode
    #: What tells this answer apart from the others of the same result: its letter's label
    #: conditions (well-formedness left out), for display.
    shown: z3.BoolRef | None = None
    #: The registers it binds (`binding_text`); shown with `render(bindings=True)`.
    binds: str | None = None


@dataclass
class Choice:
    """One entry of an agent node's decision list."""

    #: Where this entry applies (closed over the path's values), after the earlier entries.
    region: z3.BoolRef
    move: Move
    tag: str
    #: The move with its own values free: what the agent's call must satisfy.
    formula: z3.BoolRef
    example: RawEvent | None
    #: True: the move is the target action itself, accepted — a leaf.
    target: bool
    #: After a call with a response, the environment's answers; else the next agent node.
    answers: list[Answer] | None = None
    next: AgentNode | None = None
    #: The registers it binds (`binding_text`); shown with `render(bindings=True)`.
    binds: str | None = None


@dataclass
class AgentNode:
    q: int
    mask: frozenset
    #: Agent calls still allowed, this one included (Γ ⊨ Obj_rank here).
    rank: int
    context: z3.BoolRef
    choices: list[Choice] = field(default_factory=list)
    truncated: bool = False
    uncovered: bool = False
    #: Some region could not be decided (solver UNKNOWN or budget).
    incomplete: bool = False


@dataclass
class Strategy:
    action: str
    k: int
    root: AgentNode
    nodes: int = 0
    solver_calls: int = 0
    unknown: int = 0

    def walk(self) -> Iterator[AgentNode]:
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node
            for choice in node.choices:
                if choice.next is not None:
                    stack.append(choice.next)
                for answer in choice.answers or ():
                    stack.append(answer.next)

    @property
    def complete(self) -> bool:
        """No node cut, uncovered or undecided: the whole tree is shown."""
        return not any(n.truncated or n.uncovered or n.incomplete for n in self.walk())

    @property
    def sound(self) -> bool:
        """No node uncovered: every shown node keeps the guarantee."""
        return not any(n.uncovered for n in self.walk())


# --- building --------------------------------------------------------------------------


class StrategyBuilder:
    """`plain` is the plain *game* table with its environment tables (`table.environment`);
    `objective(action, j)` the game table of `WithinK(@action, j)`, also with them."""

    def __init__(self, stepper: Stepper, plain: CoReachTable,
                 objective: Callable[[str, int], CoReachTable], *,
                 timeout_ms: int | None = 5000) -> None:
        if plain.semantics != "game" or plain.environment is None:
            raise ValueError("a strategy needs the plain game table with its environment "
                             "tables (compile with --semantics game)")
        self.stepper = stepper
        self.plain = plain
        self.objective = objective
        self.timeout_ms = timeout_ms
        self.agent_events, self.responses = split_events(stepper.policy)
        self.reduction = Reduction()
        #: Check Γ ⊨ Obj at every agent node (one more solver call each); tests turn it on.
        self.check_invariant = False

    # -- the tables, read at a move's target ----------------------------------------------

    def _env(self, table: CoReachTable, call: str) -> CoReachTable:
        env = table.environment or {}
        if call not in env:
            raise ValueError(f"the table holds no environment table for {call!r}; "
                             "rebuild the game artifact")
        return env[call]

    def onward(self, move: Move, rank: int, action: str, base) -> z3.BoolRef | None:
        """What must hold after `move` for it to be a choice at rank `rank`; None if it
        cannot be one (another call when no call is left after it)."""
        if move.action == action:
            table = self._env(self.plain, action) if action in self.responses else self.plain
        elif rank <= 1:
            return None
        else:
            obj = self.objective(action, rank - 1)
            table = self._env(obj, move.action) if move.action in self.responses else obj
        return self.stepper.onward(table, move.target, move.after, base)

    def obligation(self, action: str, rank: int, q: int, mask, base) -> z3.BoolRef:
        return self.stepper.onward(self.objective(action, rank), q, mask, base)

    # -- variables -------------------------------------------------------------------------

    def own(self, move: Move, tag: str) -> list:
        """The constants a move introduces: its locals and offered values (freshened by
        `tag`) and the registers it binds."""
        ctx = self.stepper.steps.ctx
        out = [ctx.var(T.Var(f"{v.name}#{tag}", v.sort, v.kind))
               for v in (*move.step.locals, *offered(move.step))]
        out += [self.stepper.steps.y(r) for r in sorted(move.after - move.before)]
        return out

    def region(self, formula: z3.BoolRef, move: Move, tag: str) -> z3.BoolRef:
        reduced, kept = eliminate(z3.simplify(formula), self.own(move, tag), self.reduction)
        if kept:
            reduced = z3.Exists(list(kept), reduced)
        return z3.simplify(reduced)

    # -- the build -------------------------------------------------------------------------

    def build(self, state: SliceState, action: str, k: int, *, max_depth: int | None = None,
              max_nodes: int = 200, budget: Budget | None = None) -> Strategy | None:
        """The strategy forcing an accepted `action` within `k` agent calls from `state`,
        or None when there is none (the `WithinK(@action, k)` game table says no)."""
        if action not in self.agent_events:
            raise ValueError(f"{action!r} is the environment's: a strategy targets an "
                             "agent call")
        budget = budget or Budget.of(None, self.timeout_ms)
        base = frozenset(state.bound)
        if k < 1 or self.objective(action, k).query(
                state.q, state.store.values, state.slice_id,
                timeout_ms=budget.timeout()) != "SAT":
            return None
        root = AgentNode(state.q, base, k, z3.BoolVal(True))
        strategy = Strategy(action, k, root)
        counter = iter(range(1 << 30))
        frontier = [(root, 0)]                 # breadth-first, so caps cut the deep end
        while frontier:
            node, depth = frontier.pop(0)
            strategy.nodes += 1
            if (max_depth is not None and depth >= max_depth) or strategy.nodes > max_nodes:
                node.truncated = True
                continue
            if self.check_invariant:
                self._check(node, action, state, base, budget)
            for child in self._expand(node, state, action, base, budget, counter):
                frontier.append((child, depth + 1))
        strategy.solver_calls = budget.solver_calls
        strategy.unknown = budget.unknown
        return strategy

    def _check(self, node: AgentNode, action: str, state, base, budget) -> None:
        holds = self.obligation(action, node.rank, node.q, node.mask, base)
        status, _ = self.stepper.solve([node.context, z3.Not(holds)], state, budget)
        if status != "UNSAT":
            node.uncovered = True

    def _expand(self, node: AgentNode, state: SliceState, action: str, base,
                budget: Budget, counter) -> list[AgentNode]:
        solve = self.stepper.solve
        candidates = sorted(
            (m for m in self.stepper.moves(node.q, node.mask) if m.action in self.agent_events),
            key=lambda m: (m.action != action, m.action, sorted(m.letter)))
        covered: list[z3.BoolRef] = []
        children: list[AgentNode] = []
        for move in candidates:
            status, _ = solve([node.context, *map(z3.Not, covered)], state, budget)
            if status == "UNSAT":
                break
            if status != "SAT":
                node.incomplete = True
                break
            onward = self.onward(move, node.rank, action, base)
            if onward is None:
                continue
            tag = f"n{next(counter)}"
            formula = z3.And(self.stepper.move_formula(move, tag, base), onward)
            region = self.region(formula, move, tag)
            if z3.is_false(region):
                continue
            rest = [node.context, *map(z3.Not, covered)]
            status, model = solve([*rest, formula], state, budget)
            if status == "UNKNOWN":
                node.incomplete = True
                continue
            if status != "SAT":
                continue
            choice = Choice(region, move, tag, formula,
                            self._event(move, tag, model, state), move.action == action,
                            binds=binding_text(self.stepper.policy, move))
            node.choices.append(choice)
            covered.append(region)
            if choice.target:
                continue
            context = z3.And(*rest, formula)
            if move.action in self.responses:
                choice.answers = self._answers(move, context, node.rank - 1, state, base,
                                               budget, counter)
                children.extend(a.next for a in choice.answers)
            else:
                choice.next = AgentNode(move.target, move.after, node.rank - 1, context)
                children.append(choice.next)
        else:
            status, _ = solve([node.context, *map(z3.Not, covered)], state, budget)
            if status == "SAT":
                node.uncovered = True
            elif status != "UNSAT":
                node.incomplete = True
        for child in children:
            self._tighten(child, action, state, base, budget)
        return children

    def _answers(self, call: Move, context, rank: int, state, base, budget,
                 counter) -> list[Answer]:
        out = []
        results = set(self.responses[call.action])
        for move in self.stepper.moves(call.target, call.after):
            if move.action not in results:
                continue
            tag = f"n{next(counter)}"
            formula = self.stepper.move_formula(move, tag, base)
            status, model = self.stepper.solve([context, formula], state, budget)
            if status == "UNSAT":
                continue
            example = self._event(move, tag, model, state) if status == "SAT" else None
            node = AgentNode(move.target, move.after, rank, z3.And(context, formula))
            node.incomplete = status != "SAT"
            out.append(Answer(move, tag, formula, example, node,
                              self._letter(move, tag, base),
                              binding_text(self.stepper.policy, move)))
        return out

    def _letter(self, move: Move, tag: str, base) -> z3.BoolRef:
        """The move's letter as label conditions: which labels hold, which do not."""
        stepper = self.stepper
        parts = []
        for name in sorted(n for n in move.step.labels if n in stepper.letters.relevant):
            formula = move.step.labels[name]
            parts.append(formula if name in move.letter else T.Not(formula))
        expr = stepper.steps.ctx.formula(T.conjoin(*parts))
        expr = stepper.steps.freshen(expr, (*move.step.locals, *offered(move.step)), tag)
        return z3.simplify(stepper.steps.lift(expr, base, move.before))

    def _tighten(self, node: AgentNode, action: str, state, base, budget) -> None:
        """Lower a node's rank to the fewest calls its whole context guarantees."""
        for rank in range(1, node.rank):
            holds = self.obligation(action, rank, node.q, node.mask, base)
            status, _ = self.stepper.solve([node.context, z3.Not(holds)], state, budget)
            if status == "UNSAT":
                node.rank = rank
                return

    def _event(self, move: Move, tag: str, model, state: SliceState) -> RawEvent | None:
        """One event satisfying the move under `model` (illustrative below the root)."""
        if model is None:
            return None
        ctx = self.stepper.steps.ctx
        payload: dict[str, Value] = {}
        for register, var in move.step.ports:
            if var.kind == T.LOCAL:
                fresh = T.Var(f"{var.name}#{tag}", var.sort, var.kind)
                payload[register] = _canon(ctx.decode(model, fresh), var.sort)
            elif register in state.store:
                payload[register] = state.store[register]
            else:
                y = self.stepper.relation.y(register)
                payload[register] = _canon(ctx.decode(model, y), y.sort)
        locals_ = {}
        for var in move.step.locals:
            fresh = T.Var(f"{var.name}#{tag}", var.sort, var.kind)
            locals_[var.name.split("@", 2)[2]] = _canon(ctx.decode(model, fresh), var.sort)
        return RawEvent(state.slice_id or WITNESS_ID, move.action, payload, locals_)

    # -- refusal ---------------------------------------------------------------------------

    def spoiler(self, before: SliceState, event: RawEvent,
                budget: Budget | None = None) -> RawEvent | None:
        """For an agent call refused by the game: one answer to it (with values) after which
        the agent can no longer force a compliant end. None if every answer keeps a win,
        the call has no response, or the solver could not tell."""
        if event.action not in self.responses:
            return None
        budget = budget or Budget.of(None, self.timeout_ms)
        stepped = concrete_step(before, event, self.stepper.full)
        if not stepped.accepted:
            return None
        after = stepped.state
        base = frozenset(after.bound)
        results = set(self.responses[event.action])
        for move in self.stepper.moves(after.q, base):
            if move.action not in results:
                continue
            tag = "spoil"
            formula = self.stepper.move_formula(move, tag, base)
            loses = z3.Not(self.stepper.onward(self.plain, move.target, move.after, base))
            status, model = self.stepper.solve([formula, loses], after, budget)
            if status == "SAT":
                return self._event(move, tag, model, after)
        return None


# --- rendering -------------------------------------------------------------------------


def binding_text(policy, move: Move) -> str | None:
    """What `move` does to the registers, from its masks: `sets r` for a register it binds,
    `adds a new value to s` / `value already in s` for an append (a set append has both
    cases, and they are separate moves that the label conditions alone cannot tell apart).
    None when it binds nothing."""
    added = move.after - move.before
    schema = next(e for e in policy.events if e.name == move.action)
    parts = []
    for port in schema.signature.ports:
        name = port.register
        if port.mode == EXTEND:
            if any(r.startswith(f"{name}#") for r in added):
                parts.append(f"adds a new value to {name}")
            else:
                parts.append(f"value already in {name}")
        elif name in added:
            parts.append(f"sets {name}")
    return "; ".join(dict.fromkeys(parts)) or None


def _with_binds(text: str, binds: str | None, on: bool) -> str:
    return f"{text} [{binds}]" if on and binds else text

_Y = re.compile(r"\by@(\w+)")
_X = re.compile(r"\bx@(\w+)")
_LOCAL = re.compile(r"\b\w+@(\w+)@(\w+)#n\d+")


_SLICE = re.compile(r"\bs@(\w+)")
_NEGATED = {z3.Z3_OP_LE: ">", z3.Z3_OP_LT: ">=", z3.Z3_OP_GE: "<", z3.Z3_OP_GT: "<="}
_INFIX = {z3.Z3_OP_LE: "<=", z3.Z3_OP_LT: "<", z3.Z3_OP_GE: ">=", z3.Z3_OP_GT: ">",
          z3.Z3_OP_ADD: "+", z3.Z3_OP_SUB: "-", z3.Z3_OP_MUL: "*"}


def _name(text: str) -> str:
    text = _LOCAL.sub(lambda m: f"{m.group(1)}.{m.group(2)}", text)
    for pattern in (_Y, _X, _SLICE):
        text = pattern.sub(lambda m: m.group(1), text)
    return text


def _show(e, top: bool = False) -> str:
    def wrap(text: str) -> str:
        return text if top else f"({text})"

    if z3.is_true(e):
        return "true"
    if z3.is_false(e):
        return "false"
    if z3.is_and(e):
        return wrap(" and ".join(_show(c) for c in e.children()))
    if z3.is_or(e):
        return wrap(" or ".join(_show(c) for c in e.children()))
    if z3.is_not(e):
        (c,) = e.children()
        if z3.is_eq(c):
            a, b = c.children()
            return f"{_show(a)} != {_show(b)}"
        if z3.is_app(c) and c.decl().kind() in _NEGATED:
            a, b = c.children()
            return f"{_show(a)} {_NEGATED[c.decl().kind()]} {_show(b)}"
        return f"not {_show(c)}"
    if z3.is_eq(e):
        a, b = e.children()
        return f"{_show(a)} == {_show(b)}"
    if z3.is_distinct(e):
        return wrap(" != ".join(_show(c) for c in e.children()))
    if z3.is_app(e) and e.decl().kind() in _INFIX and e.num_args() == 2:
        a, b = e.children()
        return wrap(f"{_show(a)} {_INFIX[e.decl().kind()]} {_show(b)}")
    if z3.is_string_value(e):
        return repr(e.as_string())
    if z3.is_quantifier(e):
        return _name(str(e))
    if z3.is_const(e):
        return _name(str(e))
    return _name(str(e))


def condition_text(expr: z3.BoolRef) -> str:
    """A condition as text: infix, registers and the slice id by name, an event's locals as
    `action.local`."""
    return " ".join(_show(z3.simplify(expr), top=True).split())


def _call(event: RawEvent | None, action: str) -> str:
    if event is None:
        return f"{action}(…)"
    args = ", ".join(f"{k}={v!r}" for k, v in {**event.payload, **event.locals}.items())
    return f"{action}({args})"


def render(strategy: Strategy, *, bindings: bool = False) -> str:
    """The tree as indented text: decision lists at agent nodes, a branch per answer.
    `bindings`: also say what each call and answer binds (`binding_text`)."""
    lines = [f"{strategy.action} guaranteed within {strategy.k} agent call(s), whatever the "
             f"tools return:"]

    def agent(node: AgentNode, indent: str) -> None:
        if node.truncated:
            lines.append(f"{indent}… still guaranteed within {node.rank} call(s)")
            return
        if node.uncovered:
            lines.append(f"{indent}!! not every case is covered here")
        several = len(node.choices) > 1
        for i, choice in enumerate(node.choices):
            guard = ""
            if several:
                guard = ("otherwise " if i == len(node.choices) - 1 and i > 0 else
                         f"if {condition_text(choice.region)}: ")
            mark = "  ✓ accepted" if choice.target else ""
            call = _with_binds(_call(choice.example, choice.move.action), choice.binds,
                               bindings)
            lines.append(f"{indent}{guard}call {call}{mark}")
            inner = indent + ("    " if several else "")
            if choice.answers is not None:
                for answer in choice.answers:
                    same = sum(a.move.action == answer.move.action for a in choice.answers)
                    label = answer.move.action
                    if same > 1 and answer.shown is not None and not z3.is_true(answer.shown):
                        label += f" with {condition_text(answer.shown)}"
                    label = _with_binds(label, answer.binds, bindings)
                    lines.append(f"{inner}├ returns {label}:")
                    agent(answer.next, inner + "│   ")
            elif choice.next is not None:
                agent(choice.next, inner)
        if node.incomplete:
            lines.append(f"{indent}(some cases could not be decided)")

    agent(strategy.root, "  ")
    return "\n".join(lines)


def to_data(strategy: Strategy, event_json: Callable[[RawEvent | None], object], *,
            bindings: bool = False) -> dict:
    """The tree as JSON-ready data. `example` values below the first call are illustrative:
    they depend on what the tools return. `bindings`: each call and answer gets `binds`."""

    def agent(node: AgentNode) -> dict:
        out: dict = {"calls_left": node.rank}
        if node.truncated:
            out["truncated"] = True
            return out
        choices = []
        several = len(node.choices) > 1
        for choice in node.choices:
            item: dict = {"action": choice.move.action,
                          "when": condition_text(choice.region) if several else None,
                          "example": event_json(choice.example),
                          "accepted_here": choice.target}
            if bindings:
                item["binds"] = choice.binds
            if choice.answers is not None:
                item["answers"] = [
                    {"result": a.move.action,
                     "when": condition_text(a.shown) if a.shown is not None else None,
                     **({"binds": a.binds} if bindings else {}),
                     "then": agent(a.next)} for a in choice.answers]
            elif choice.next is not None:
                item["then"] = agent(choice.next)
            choices.append(item)
        out["choices"] = choices
        if node.uncovered:
            out["uncovered"] = True
        if node.incomplete:
            out["incomplete"] = True
        return out

    return {"action": strategy.action, "within_calls": strategy.k,
            "complete": strategy.complete, "plan": agent(strategy.root)}

