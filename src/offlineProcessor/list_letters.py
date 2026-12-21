"""Letters of a policy with list persistent variables (M14, list channel only).

Letter enumeration (`letters.py`) leaves registers free: a letter is feasible if *some*
stored values make its labels hold. A list is the same kind of thing — stored values the
event does not choose — but `e in L` has no solver encoding until a mask fixes how many
slots are filled. So for enumeration each `e in L` occurrence (and each atom reading
`len(L)`, `last(L)` or `prev(L)`, F3) becomes a fresh, free Boolean:
over every fill level and content, membership can be either value. That can only admit more
letters, which is sound — the automaton is only ever run on letters events really carry —
and it leaves `letters.py` itself untouched.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

from ..core import theory_ast as T
from ..core.policy import uses_lists


def free_membership(node: T.Formula, fresh) -> T.Formula:
    """`node` with every `InList`, and every atom reading `len`/`last`/`prev` (F3), replaced
    by a fresh Boolean local from `fresh()`: like membership, those reads have no encoding
    until a mask fixes the fill level."""
    if isinstance(node, T.InList):
        return T.BoolVar(fresh())
    if isinstance(node, (T.Cmp, T.InSet, T.InRegex, T.BoolVar)) and T.list_reads(node):
        return T.BoolVar(fresh())
    if isinstance(node, T.Not):
        return T.Not(free_membership(node.operand, fresh))
    if isinstance(node, T.And):
        return T.And(tuple(free_membership(f, fresh) for f in node.operands))
    if isinstance(node, T.Or):
        return T.Or(tuple(free_membership(f, fresh) for f in node.operands))
    return node


def letters_view(policy):
    """The policy as letter enumeration should see it: unchanged without lists."""
    if not uses_lists(policy):
        return policy
    counter = itertools.count()

    def fresh() -> T.Var:
        return T.Var(f"in@{next(counter)}", T.BOOL, T.LOCAL)

    events = tuple(replace(e, well_formed=free_membership(e.well_formed, fresh))
                   for e in policy.events)
    labels = tuple(replace(label, when=free_membership(label.when, fresh))
                   for label in policy.labels)
    return replace(policy, events=events, labels=labels)


def with_hidden_labels(policy):
    """`letters.with_hidden_labels` for a list policy: which actions can carry none of their
    labels is decided on the letter view; the hidden labels are added to the policy itself.

    The view can only admit more letters, so this may add a hidden label an action does not
    strictly need. That is harmless: the formula never reads one, and an objective about the
    action is then decided by the action's name, which is always right."""
    from dataclasses import replace as _replace

    from ..core import theory_ast as T
    from ..core.policy import EventLabel
    from .letters import hidden_label, unlabelled_actions

    declared = {label.name for label in policy.labels}
    extra = []
    for action in unlabelled_actions(letters_view(policy)):
        name = hidden_label(action)
        if name in declared:
            continue
        schema = policy.event_table[action]
        extra.append(EventLabel(name, schema.signature, action, T.TRUE, schema.span))
    return _replace(policy, labels=(*policy.labels, *extra)) if extra else policy
