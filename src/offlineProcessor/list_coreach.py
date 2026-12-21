"""M14 — `CoReach` for policies with list persistent variables (list channel only).

The layered construction of `coreach.py` is reused unchanged: it reads masks, upward
successors, `H`/`U` and the `x := y` lift only through its relation, and every one of those
means the same thing over a `ListStepRelation` — slots are registers, masks are
prefix-filled, `masks` is a linear extension of the lattice from the top, and a *present*
edge stays in its layer while a *fresh* one goes up. The table and its query are the plain
ones too: a slice's store holds its slots under their slot names, so the bound set of the
store is the entry's mask.

What is list-specific is only the relation. So this module is a thin entry point that
refuses anything else, which keeps the plain channel's `compute_coreach` callers honest.
"""

from __future__ import annotations

from .coreach import compute_coreach
from .list_step_relation import ListStepRelation
from .table import CoReachTable


def compute_list_coreach(relation: ListStepRelation, **kw) -> CoReachTable:
    if not isinstance(relation, ListStepRelation):
        raise TypeError("compute_list_coreach runs on a ListStepRelation")
    return compute_coreach(relation, **kw)
