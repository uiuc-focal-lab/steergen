"""F6 — the explicit game oracle. A test instrument, never run by the monitor.

It answers the question of `game_coreach` — can the agent force acceptance whatever the
environment answers? — by the dumbest exact method: build the concrete game graph reachable
from one position, with every value drawn from finite domains, and compute the agent's
attractor by iteration. It steps events with `concrete_step` and shares no code with the
step relation or `game_coreach`; it is exact when every sort is finite.

Positions: `("A", config)` (the agent to move) and `("E", c, config)` (the agent's call `c`
just happened; one of its results comes next).

- An agent position wins if its automaton state is accepting (the agent ends the trace), or
  some accepted agent event leads to a winning position.
- An environment position wins if some result of `c` is possible, and every possible one
  leads to a winning agent position. "Possible" means `concrete_step` accepts it: the
  automaton is complete, so a violating result is accepted into a rejecting sink, where the
  agent loses, and only ill-formed values are not moves at all.
"""

from __future__ import annotations

from .baseline import ExplicitOracle, _key
from .game_coreach import split_events


class GameOracle(ExplicitOracle):
    """`objective` (an `objective.Objective`, prepared by `calls_only` for the policy) adds
    a goal: positions then carry the objective's progress, read with `advance_event` on the
    labels each event carries, and the agent may end only where `done(progress)` holds."""

    def __init__(self, policy, dfa, domains=None, *, objective=None):
        super().__init__(policy, dfa, domains, objective=objective)
        self.agent_events, self.responses = split_events(policy)

    def _moves(self, state, names, progress):
        for event in self.events(state):
            if event.action not in names:
                continue
            from ..onlineProcessor.concrete_step import concrete_step
            result = concrete_step(state, event, self.ctx)
            if result.accepted:
                after = progress if self.reference is None else \
                    self.reference.advance_event(progress, event.action, result.labels)
                yield event.action, result.state, after

    def _successors(self, node):
        if node[0] == "A":
            _, state, progress = node
            out = []
            for action, after, p in self._moves(state, set(self.agent_events), progress):
                out.append(("E", action, after, p) if action in self.responses
                           else ("A", after, p))
            return out
        _, call, state, progress = node
        return [("A", after, p)
                for _, after, p in self._moves(state, set(self.responses[call]), progress)]

    def _start(self):
        return None if self.reference is None else self.reference.start()

    def _ends(self, node) -> bool:
        return node[1].q in self.terminal and (
            self.reference is None or self.reference.done(node[2]))

    def _solve(self, root) -> bool:
        def key(node):
            return (node[0], node[1], _key(node[2]), node[3]) if node[0] == "E" else \
                (node[0], _key(node[1]), node[2])
        graph, nodes, stack = {}, {}, [root]
        nodes[key(root)] = root
        while stack:
            node = stack.pop()
            k = key(node)
            if k in graph:
                continue
            succ = self._successors(node)
            graph[k] = [key(s) for s in succ]
            for s in succ:
                nodes.setdefault(key(s), s)
                if key(s) not in graph:
                    stack.append(s)
        win = {k for k, node in nodes.items() if node[0] == "A" and self._ends(node)}
        changed = True
        while changed:
            changed = False
            for k, succ in graph.items():
                if k in win:
                    continue
                if k[0] == "A":
                    ok = any(s in win for s in succ)
                else:
                    ok = bool(succ) and all(s in win for s in succ)
                if ok:
                    win.add(k)
                    changed = True
        return key(root) in win

    def agent_wins(self, state) -> bool:
        """The agent, to move at `state`, can force acceptance."""
        return self._solve(("A", state, self._start()))

    def environment_loses(self, call: str, state) -> bool:
        """`call` has just moved the slice to `state`; the agent wins whatever answers it."""
        return self._solve(("E", call, state, self._start()))
