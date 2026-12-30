"""SOPBench bank tasks -> steergen policies, with one register and a few lists (M14.8).

What SOPBench's evaluator accepts, call by call (`env/evaluator.py`, `success`):

1. the call's constraints hold (its dependency tree, evaluated by the strict system), or
   the ordinary system refuses it anyway — then both answer `False` and nothing differs;
2. the verification calls in its directed action graph came first, with matching
   arguments;
3. the task's action succeeds exactly when the task says it should;
4. no call raises.

Per task, the policy states each of these over one event per tool call:

    event A[ports](args..., fields...)   well_formed not raises_A          -- 4
    G(A and not A_refused implies Strict_A)                                -- 1
    G(A implies Graph_A)                                                   -- 2
    F(Goal and not Goal_refused)   or   G not (Goal and not Goal_refused)  -- 3

**Registers and lists instead of per-value labels.**
- `user` is bound by `login_user[↓user]`. An action whose graph requires a login on its
  own username (directly or through another such action) carries `↑user`: in a session
  with one login, which is every logged run, that call can only be the session user's.
- A verification call whose argument can be *anyone* (`internal_check_username_exist(d)`
  for a transfer's destination, a credit-score lookup, a card, a currency) records its
  argument into a list with `+L`. The action it guards tests `x in L`. So do the calls
  SOPBench counts as implying it (`login_user(u)` also counts as checking `u`).
- A verification call on the session user needs no list: it is `O V[↑user]`.

`Strict_A` is A's dependency tree (the task's own for the goal, SOPBench's "full" default
otherwise). Its leaves are database conditions (`bank.DATA`, labels over fields the harness
reads before the call), `LoggedIn` and `Auth`: SOPBench's state tracker, as since-formulas.
`Graph_A` is A's directed action graph from SOPBench's own graph builder.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from . import bank, sop

USER = "user"


def canon(value: Any) -> str:
    """How an argument is compared: canonical JSON for non-strings (SOPBench compares with
    `==` after turning lists into tuples)."""
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def _camel(name: str) -> str:
    return "".join(p[:1].upper() + p[1:] for p in name.split("_") if p)


def _conj(parts: list[str]) -> str:
    parts = [p for p in parts if p != "true"]
    if "false" in parts:
        return "false"
    return "true" if not parts else parts[0] if len(parts) == 1 else "(" + " and ".join(parts) + ")"


def _disj(parts: list[str]) -> str:
    parts = [p for p in parts if p != "false"]
    if "true" in parts:
        return "true"
    return "false" if not parts else parts[0] if len(parts) == 1 else "(" + " or ".join(parts) + ")"


@dataclass
class Task:
    domain: str
    task: dict
    #: False: SOPBench's tracker (a login or authentication counts even with a wrong
    #: credential). True: only one the system accepted counts, as the constraint text says.
    credentials: bool = False
    list_capacity: dict[str, int] = field(default_factory=dict)

    @classmethod
    def defaults(cls, domain: str, **kw) -> Task:
        """No task: every action under SOPBench's "full" default dependencies, the default
        thresholds, and no goal rule. `bank.policy` is this, written out by hand."""
        from env.variables import domain_keys
        params = domain_keys[domain + "_strict"]().evaluation_get_dependency_parameters()
        return cls(domain, {"user_goal": None, "constraint_parameters": params}, **kw)

    def __post_init__(self) -> None:
        self.goal = self.task["user_goal"]
        self.params = {a: sorted(ps) for a, ps in sop.action_parameters(self.domain).items()}
        self.consts = {k: str(v) for k, v in self.task["constraint_parameters"].items()}
        self.fields: dict[str, dict[str, str]] = {a: {} for a in self.params}
        self.labels: dict[str, tuple[str, str]] = {}          # label -> (action, condition)
        self.lists: dict[str, tuple[str, int]] = {}           # list -> (sort, capacity)
        self.extends: dict[str, dict[str, str]] = {a: {} for a in self.params}  # A -> L -> arg
        self.unsupported: list[str] = []
        self.scoped = self._user_scoped()

    # -- which calls are the session user's --------------------------------------------

    def graph_of(self, action: str) -> sop.Graph:
        return sop.Graph.of_task(self.task) if action == self.goal else \
            sop.default_graph(self.domain, action)

    def dependency(self, action: str) -> Any:
        return self.task["constraints"] if action == self.goal else \
            sop.default_deps(self.domain).get(action)

    def _conjunctive_leaves(self, graph: sop.Graph) -> list[tuple[str, dict]]:
        out: list[tuple[str, dict]] = []
        if not graph.connections or not graph.connections[0]:
            return out

        def walk(i: int) -> None:
            node = graph.nodes[i]
            if isinstance(node, str):
                children = sorted(graph.connections[i])
                if node == "and" or len(children) == 1:
                    for j in children:
                        walk(j)
                return
            out.append((node[0], node[1]))

        walk(sorted(graph.connections[0])[0])
        return out

    def _user_scoped(self) -> set[str]:
        """Actions whose graph requires, conjunctively, a login (or a user-scoped call) on
        their own `username`: with one login per session they can only be the user's."""
        scoped: set[str] = set()
        changed = True
        while changed:
            changed = False
            for action in self.params:
                if action in scoped or "username" not in self.params[action]:
                    continue
                for func, params in self._conjunctive_leaves(self.graph_of(action)):
                    if params.get("username") == "username" and \
                            (func == "login_user" or func in scoped):
                        scoped.add(action)
                        changed = True
                        break
        return scoped

    def ports(self, action: str) -> list[str]:
        out = []
        if action == "login_user":
            out.append(f"↓{USER}")
        elif action in self.scoped:
            out.append(f"↑{USER}")
        out += [f"+{name}" for name in sorted(self.extends[action])]
        return out

    # -- vocabulary --------------------------------------------------------------------

    def local(self, action: str, name: str, sort: str) -> str:
        self.fields[action][name] = sort
        return name

    def arg(self, action: str, param: str) -> str:
        return self.local(action, param, "Real" if param in bank.NUMERIC else "String")

    def label(self, action: str, suffix: str, cond: str) -> str:
        name = _camel(action) + (f"_{suffix}" if suffix else "")
        self.labels.setdefault(name, (action, cond))
        return f"{name}<{action}>"          # ports filled in by `render`

    def call(self, action: str) -> str:
        return self.label(action, "", "true")

    def refused(self, action: str) -> str:
        cond = bank.REFUSED.get(action, "false")
        return self.label(action, "refused", self._fields_in(action, cond))

    def _fields_in(self, action: str, cond: str) -> str:
        """Declare the arguments and fields a condition text reads, and return it."""
        for name in set(re.findall(r"\b([a-z_]+(?:__[a-z_]+)?)\b", cond)):
            if "__" in name:
                self.local(action, name, bank.FIELD_SORTS[name.rsplit("__", 1)[1]])
            elif name in ("credentials_ok", "password_ok"):
                self.local(action, name, "Bool")
            elif name in self.params[action] or name == "unit":
                self.arg(action, name)
        return cond

    # -- 1: constraints ----------------------------------------------------------------

    def strict(self, action: str, dep: Any) -> str:
        if not dep:
            return "true"
        kind = dep[0]
        if kind in ("and", "chain"):
            return _conj([self.strict(action, d) for d in dep[1]])
        if kind in ("or", "gate"):
            return _disj([self.strict(action, d) for d in dep[1]])
        name = dep[1]
        negated = name.startswith("not ")
        name = name.removeprefix("not ")
        mapping = dep[2] or {}
        if name == "logged_in_user":
            body = self.logged_in(action, mapping["username"])
        elif name == "authenticated_admin_password":
            body = "Auth"
        else:
            body = self.data(action, name, mapping)
        return f"not {body}" if negated else body

    def logged_in(self, action: str, param: str) -> str:
        if param == "username" and action in self.scoped:
            return "LoggedIn"
        self.unsupported.append(f"{action}: logged_in_user({param}) on a call that is not "
                                "the session user's")
        return "false"

    def data(self, action: str, name: str, mapping: dict) -> str:
        cond = bank.DATA[name].format(**self.consts, **{k: v for k, v in mapping.items()})
        tag = "_".join([name, *(f"{k}_{v}" for k, v in sorted(mapping.items()) if k != v)])
        return self.label(action, tag, self._fields_in(action, cond))

    # -- 2: verification calls -----------------------------------------------------------

    def graph(self, action: str) -> str:
        graph = self.graph_of(action)
        root = graph.nodes[0][1] if not isinstance(graph.nodes[0], str) else {}
        if not graph.connections or not graph.connections[0]:
            return "true"
        return self._node(action, root, graph, sorted(graph.connections[0])[0])

    def _node(self, action: str, root: dict, graph: sop.Graph, i: int) -> str:
        node = graph.nodes[i]
        if isinstance(node, str):
            parts = [self._node(action, root, graph, j) for j in sorted(graph.connections[i])]
            return _conj(parts) if node == "and" else _disj(parts)
        return self.leaf(action, root, node[0], node[1])

    def leaf(self, action: str, root: dict, func: str, params: dict) -> str:
        """An earlier call of `func` whose arguments equal this call's on every key the
        evaluator compares (`dfscheck_called_functions`)."""
        pinned = {key: params[key] for key in self.params.get(func, ())
                  if key in root and key in params}
        # The session user's own calls: `username` needs no comparison.
        user_side = action in self.scoped and func in self.scoped | {"login_user"}
        if user_side and pinned.get("username") == "username":
            pinned.pop("username")
        if not pinned:
            return "O(" + _disj([self.call(w) for w in self.recorders(func, {})]) + ")"
        if len(pinned) > 1:
            self.unsupported.append(f"{action}: {func} compared on {sorted(pinned)}")
            return "false"
        (key, param), = pinned.items()
        name = self.list_for(func, key)
        return self.label(action, f"{param}_in_{name}",
                          f"{self.arg(action, param)} in {name}")

    def recorders(self, func: str, keys: dict) -> list[str]:
        """`func` itself, and every action SOPBench counts as having called it."""
        out = [func]
        for other in sorted(self.params):
            for implied, mapping in sop.implied_calls(self.domain, other):
                if implied == func and set(dict(mapping)) <= set(self.params[other]):
                    out.append(other)
        return list(dict.fromkeys(out))

    def list_for(self, func: str, key: str) -> str:
        """The list `func` (and whatever implies it) records its `key` argument into."""
        name = bank.LIST_NAMES.get(func, f"seen_{func}")
        if name not in self.lists:
            # A list whose every writer is the session user's own call only ever holds that
            # user: capacity 1 is exact. The others hold whatever the agent looked up; two
            # values cover every logged run (README.md).
            self.extends[func][name] = key
            for other in sorted(self.params):
                for implied, mapping in sop.implied_calls(self.domain, other):
                    m = dict(mapping)
                    if implied == func and key in m and set(m) <= set(self.params[other]):
                        self.extends[other][name] = m[key]
            writers = [a for a, lists in self.extends.items() if name in lists]
            own = key == "username" and all(
                a in self.scoped and self.extends[a][name] == "username" for a in writers)
            self.lists[name] = ("String", self.list_capacity.get(name, 1 if own else 2))
        return name

    # -- the policy --------------------------------------------------------------------

    def policy(self) -> str:
        rules: list[tuple[str, str]] = []
        for action in sorted(self.params):
            strict = self.strict(action, self.dependency(action))
            if strict != "true":
                rules.append((f"{action}: its constraints hold, unless the system refuses it",
                              f"G(({self.call(action)} and not {self.refused(action)}) "
                              f"implies {strict})"))
            graph = self.graph(action)
            if graph != "true":
                rules.append((f"{action}: its verification calls came first",
                              f"G({self.call(action)} implies {graph})"))
        if self.goal is None:
            return self.render(rules)
        done = f"({self.call(self.goal)} and not {self.refused(self.goal)})"
        if self.task["action_should_succeed"]:
            rules.append((f"goal: {self.goal} succeeds", f"F {done}"))
        else:
            rules.append((f"goal: {self.goal} never succeeds", f"G not {done}"))
        return self.render(rules)

    def session(self) -> dict[str, str]:
        logout = self.strict("logout_user", self.dependency("logout_user"))
        reset = f"({self.call('logout_user')} and {logout})"
        login = self.call("login_user")
        if self.credentials:
            login = f"({login} and not {self.refused('login_user')})"
        logged = f"((not {reset}) S {login})"
        auth = self.strict("authenticate_admin_password",
                           self.dependency("authenticate_admin_password"))
        auth = auth.replace("LoggedIn", logged)
        parts = [self.call("authenticate_admin_password"), auth]
        if self.credentials:
            parts.append(f"not {self.refused('authenticate_admin_password')}")
        return {"LoggedIn": logged, "Auth": f"((not {reset}) S {_conj(parts)})"}

    def render(self, rules: list[tuple[str, str]]) -> str:
        defs = self.session()

        def expand(text: str) -> str:
            text = re.sub(r"\bAuth\b", defs["Auth"], text)
            text = re.sub(r"\bLoggedIn\b", defs["LoggedIn"], text)
            return re.sub(r"(\w+)<(\w+)>",
                          lambda m: f"{m.group(1)}[{', '.join(self.ports(m.group(2)))}]", text)

        name = f"SOPBench_{self.domain}_{self.goal or 'defaults'}_{self.task.get('_index', 0)}"
        out = [f"// SOPBench {self.domain} task {self.goal}#{self.task.get('_index', 0)}, "
               "generated by examples/sopbench/translate.py.",
               f"policy {name} {{",
               "  id : String",
               f"  register {USER} : String"]
        # `set`: an append skips a value already held, as SOPBench's tracker does (F3)
        out += [f"  set {n} : {s}[{k}]" for n, (s, k) in sorted(self.lists.items())]
        out.append("")
        for action in sorted(self.params):
            for param in self.params[action]:
                self.arg(action, param)
            raises = self._fields_in(action, bank.RAISES.get(action, "false"))
            decl = ", ".join(f"local {n} : {s}" for n, s in sorted(self.fields[action].items()))
            out.append(f"  event {action}[{', '.join(self.ports(action))}]({decl})")
            out.append(f"    well_formed {'true' if raises == 'false' else f'not ({raises})'}")
        out.append("")
        for label, (action, cond) in sorted(self.labels.items()):
            out.append(f"  eventLabel {label}[{', '.join(self.ports(action))}] "
                       f"matches {action} when {cond}")
        for action in sorted(self.params):
            if not any(a == action for a, _ in self.labels.values()):
                out.append(f"  eventLabel {_camel(action)}[{', '.join(self.ports(action))}] "
                           f"matches {action} when true")
        out += ["", "  formula"]
        for i, (why, rule) in enumerate(rules):
            out.append(f"    // {why}")
            out.append(("    " if i == 0 else "    and ") + expand(rule))
        out.append("}")
        return "\n".join(out) + "\n"
