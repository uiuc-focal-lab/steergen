"""The one place that picks the plain or the list channel (M14).

A policy that declares no list persistent variable gets `StepRelation` and
`compute_coreach`, exactly as before M14, and never imports a list module. A policy that
declares one gets `ListStepRelation` and `compute_list_coreach`. Every caller that builds a
table — `monitor.build`, `artifact.build.assemble`, `objective` — goes through here, and so
does the explainer, for its relation, its hidden labels and its letters map.
"""

from __future__ import annotations

from ..core.policy import uses_lists
from .step_relation import StepRelation
from .table import CoReachTable


def relation_for(policy, dfa, *, reachable_only: bool = True) -> StepRelation:
    if uses_lists(policy):
        from .list_step_relation import ListStepRelation
        return ListStepRelation(policy, dfa, reachable_only=reachable_only)
    return StepRelation(policy, dfa, reachable_only=reachable_only)


#: F6: how the environment's events are read. "coop": chosen with the agent (the paper's
#: extendability); "game": by an adversary (`game_coreach`).
SEMANTICS = ("coop", "game")


def coreach_for(policy, dfa, *, semantics: str = "coop", **kw) -> CoReachTable:
    if semantics not in SEMANTICS:
        raise ValueError(f"no semantics {semantics!r}: one of {', '.join(SEMANTICS)}")
    relation = relation_for(policy, dfa)
    if semantics == "game":
        kw.pop("reduce", None)       # the game construction always eliminates
        return game_table(relation, **kw)
    if uses_lists(policy):
        from .list_coreach import compute_list_coreach
        return compute_list_coreach(relation, **kw)
    # Not at import: the explainer of a loaded artifact reads `relation_for` without it.
    from .coreach import compute_coreach
    return compute_coreach(relation, **kw)


def game_table(relation, *, with_environment: bool = True, **kw) -> CoReachTable:
    """`compute_game_coreach` as one `CoReachTable` of the agent's entries, marked "game",
    carrying the environment tables when asked (the plain table: the guard reads them)."""
    from .game_coreach import compute_game_coreach
    game = compute_game_coreach(relation, **kw)
    table = game.agent
    table.semantics = "game"
    for t in game.environment.values():
        t.semantics = "game"
    table.environment = dict(game.environment) if with_environment else None
    return table


def closed_coreach_for(policy, dfa) -> CoReachTable:
    """The `closed` measurement arm over either channel's relation."""
    from .closed_coreach import compute_closed_coreach
    return compute_closed_coreach(relation_for(policy, dfa))


def with_hidden_labels_for(policy):
    """`letters.with_hidden_labels`, decided on the list letter view when there are lists."""
    if uses_lists(policy):
        from .list_letters import with_hidden_labels
        return with_hidden_labels(policy)
    from .letters import with_hidden_labels
    return with_hidden_labels(policy)


def action_letters_for(policy, relevant=None):
    """`letters.action_letters`, over the list letter view when there are lists: membership
    is free there, so the map can only hold more letters than events carry. Every reader is
    sound under that — the explainer's moves re-assert each label exactly, and the
    obligations graph is already an over-approximation."""
    from .letters import action_letters
    if uses_lists(policy):
        from .list_letters import letters_view
        policy = letters_view(policy)
    return action_letters(policy, relevant)
