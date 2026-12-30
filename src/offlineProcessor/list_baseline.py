"""M14 — the bounded oracles on the list channel. Test instruments, never run by a monitor.

`ExplicitOracle` searches concrete configurations through `concrete_step`; the only thing it
cannot already do for a list policy is *offer* a value on a `+L` port, which this subclass
adds (every value of the list's element sort). It still shares no code with the list
channel's offline relation.

`SymbolicOracle` needs no change: it unrolls whatever relation it is given, here a
`ListStepRelation`. Its bound counts slot registers as registers, which over-counts the
prefix-filled masks — a larger bound is still exact.

`list_configurations` enumerates every `(q, B, nu)` a list policy can be in: any subset of
the ordinary registers, and for each list a fill level with any values in its slots, repeats
included (F3: an append always takes a slot); a `set` holds distinct values only.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import combinations, permutations, product

from ..core.events import RawEvent
from ..core.policy import slot
from ..core.ports import BIND, EXTEND
from ..onlineProcessor.slice_state import RegisterStore, SliceState
from .baseline import WITNESS_ID, ExplicitOracle, _table_masks


class ListExplicitOracle(ExplicitOracle):
    def __init__(self, policy, dfa, domains=None, *, objective=None) -> None:
        super().__init__(policy, dfa, domains, objective=objective)
        self.lists = dict(policy.list_table)
        for name, (sort, capacity) in self.lists.items():
            for i in range(capacity):
                self.sorts[slot(name, i)] = sort

    def events(self, state: SliceState) -> Iterator[RawEvent]:
        for schema in sorted(self.policy.events, key=lambda s: s.name):
            choices: list[tuple[str, str, Sequence]] = []
            feasible = True
            for port in schema.signature.ports:
                name = port.register
                if port.mode == EXTEND:
                    choices.append(("payload", name, self.domain(self.lists[name][0])))
                elif name in state.store:
                    choices.append(("payload", name, (state.store[name],)))
                elif port.mode == BIND:
                    choices.append(("payload", name, self.domain(self.sorts[name])))
                else:
                    feasible = False
            if not feasible:
                continue
            for local, sort in schema.locals:
                choices.append(("locals", local, self.domain(sort)))
            for values in product(*(c[2] for c in choices)):
                payload = {n: v for (h, n, _), v in zip(choices, values, strict=True)
                           if h == "payload"}
                locals_ = {n: v for (h, n, _), v in zip(choices, values, strict=True)
                           if h == "locals"}
                yield RawEvent(state.slice_id or WITNESS_ID, schema.name, payload, locals_)


def list_configurations(oracle: ListExplicitOracle,
                        slice_ids: Sequence[str] = (WITNESS_ID,), *,
                        reachable_only: bool = True) -> list[SliceState]:
    """`baseline.configurations` on the list channel: every prefix-filled store over the
    masks the table holds (all of them when `reachable_only` is off)."""
    keep = _table_masks(oracle, reachable_only)
    scalars = tuple(sorted(oracle.policy.register_sorts))
    lists = sorted(oracle.lists.items())
    fillings = []
    for name, (sort, capacity) in lists:
        options = []
        for n in range(capacity + 1):
            contents = (permutations(oracle.domain(sort), n) if oracle.policy.is_set(name)
                        else product(oracle.domain(sort), repeat=n))
            for values in contents:
                options.append({slot(name, i): v for i, v in enumerate(values)})
        fillings.append(options)
    out = []
    for q in sorted(oracle.ctx.dfa.states):
        for size in range(len(scalars) + 1):
            for chosen in combinations(scalars, size):
                for values in product(*(oracle.domain(oracle.sorts[r]) for r in chosen)):
                    base = dict(zip(chosen, values, strict=True))
                    for parts in product(*fillings):
                        store = {**base}
                        for part in parts:
                            store.update(part)
                        if keep is not None and frozenset(store) not in keep:
                            continue
                        out.extend(SliceState(q, RegisterStore(store), sid)
                                   for sid in slice_ids)
    return out
