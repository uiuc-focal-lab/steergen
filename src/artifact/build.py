"""Building an artifact: the offline half of M10. Imports the whole compiler.

Everything the online phase reads is computed here, once: the checked policy with its hidden
labels, the automaton, the plain table, each registered objective's table and — unless
`explain=False` — the letters map, M9c's per-action tables and the obligations. The runtime
(`bundle.load`, `src.api`) never imports this module.
"""

from __future__ import annotations

import re
import time
from contextlib import contextmanager

from ..automata.analysis import can_reach_terminal
from ..automata.compile import compile_policy
from ..core.policy import PolicyView
from ..explain import Explainer
from ..offlineProcessor.channel import (
    action_letters_for,
    closed_coreach_for,
    coreach_for,
    with_hidden_labels_for,
)
from ..offlineProcessor.objective import (
    Eventually,
    Objective,
    ObjectiveError,
    Trivial,
    WithinK,
    compute_objective,
)
from ..parser.parse import parse
from ..parser.typecheck import check
from .bundle import ARMS, CLOSED, QE, Artifact, Explanations, TableStore

_OBJECTIVE = re.compile(r"^\s*(Eventually|WithinK)\(\s*([^,()]+?)\s*(?:,\s*(\d+)\s*)?\)\s*$")


def parse_objective(text: str) -> Objective:
    """`Eventually(A)`, `Eventually(A|B)` or `WithinK(A, k)` — the ids objectives print."""
    if text.strip() == "Trivial":
        return Trivial()
    match = _OBJECTIVE.match(text)
    if match is None:
        raise ObjectiveError(
            f"cannot read objective {text!r}; write Eventually(Label), "
            f"Eventually(A|B) or WithinK(Label, k)")
    kind, labels, k = match.groups()
    names = tuple(sorted(name.strip() for name in labels.split("|")))
    label = names[0] if len(names) == 1 else names
    if kind == "Eventually":
        if k is not None:
            raise ObjectiveError(f"Eventually takes no bound: {text!r}")
        return Eventually(label)
    if k is None:
        raise ObjectiveError(f"WithinK needs a bound: {text!r}")
    return WithinK(label, int(k))


def build(source: str, *, filename: str = "<policy>", objectives=(),
          explain: bool = True, k_max: int = 5, workers: int = 1, arm: str = QE,
          semantics: str = "coop", timings: dict[str, float] | None = None) -> Artifact:
    """Compile a policy and every table the online phase will read.

    `objectives` are `Objective` values or their ids as text. `explain` stores M9c's
    pieces for `k_max`. `arm` is a measurement arm of `assemble`. Raises `DiagnosticError`
    for a policy that does not check. A `timings` dict is filled with the seconds each
    stage took (`STAGES`), in order.
    """
    _check_arm(arm, objectives, explain)
    with _stage(timings, "parse and typecheck"):
        checked = check(parse(source, filename))
    with _stage(timings, "automaton"):
        dfa = compile_policy(checked).dfa
    return assemble(source, checked, dfa, objectives=objectives,
                    explain=explain, k_max=k_max, workers=workers, arm=arm,
                    semantics=semantics, timings=timings)


#: The stages `build` times, in the order they run (those that do not run are left out).
STAGES = ("parse and typecheck", "automaton", "extendability table", "game table",
          "objective tables", "explanation tables")


@contextmanager
def _stage(timings: dict[str, float] | None, name: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        if timings is not None:
            timings[name] = timings.get(name, 0.0) + time.perf_counter() - start


def _check_semantics(semantics: str, arm: str) -> None:
    from ..offlineProcessor.channel import SEMANTICS
    if semantics not in SEMANTICS:
        raise ValueError(f"no semantics {semantics!r}: one of {', '.join(SEMANTICS)}")
    if semantics == "game" and arm != QE:
        raise ValueError("the game tables are built with quantifier elimination only")


def _check_arm(arm: str, objectives, explain: bool) -> None:
    """So far the arms cover the plain table only; the others read it, so they wait."""
    if arm not in ARMS:
        raise ValueError(f"no arm {arm!r}: one of {', '.join(ARMS)}")
    if arm != QE and (explain or objectives):
        raise ValueError(f"the {arm} arm builds the extendability table only: "
                         "compile with --no-explain and no objectives")


def assemble(source: str, checked, dfa, *, objectives=(), explain: bool = True,
             k_max: int = 5, workers: int = 1, arm: str = QE,
             semantics: str = "coop", timings: dict[str, float] | None = None) -> Artifact:
    """`build` after parsing and compiling: every table, for this checked policy and DFA.

    `arm` leaves the extendability table's quantifiers in, for a runtime comparison:
    `closed` as one `∃` per edge (`closed_coreach`), `noqe` as free variables renamed per
    round (`compute_coreach(reduce=False)`). A query that does not fold then goes to the
    solver, and the artifact is marked, so only a monitor opened for that arm reads it.

    `semantics="game"` (F6) also builds the game table (the agent against an adversarial
    environment, with its environment tables) and builds every objective and explanation
    table as a game table. The cooperative plain table is kept: the guard falls back to it
    when the agent has no winning move.
    """
    _check_arm(arm, objectives, explain)
    _check_semantics(semantics, arm)
    with _stage(timings, "extendability table"):
        table = (closed_coreach_for(checked, dfa) if arm == CLOSED
                 else coreach_for(checked, dfa, reduce=arm == QE))
    game = None
    if semantics == "game":
        with _stage(timings, "game table"):
            game = coreach_for(checked, dfa, semantics="game")
    # What every other table is built from, and so which semantics it has.
    plain = game if game is not None else table

    goals = tuple(parse_objective(o) if isinstance(o, str) else o for o in objectives)
    from ..offlineProcessor.symbolic import LetterQE
    shared = LetterQE(checked)
    with _stage(timings if goals else None, "objective tables"):
        objective_tables = {goal.id: compute_objective(checked, dfa, goal, plain=plain,
                                                       letter_qe=shared)
                            for goal in goals}

    # The view carries the hidden labels either way, so an artifact built without
    # explanations reads events exactly as one built with them.
    prepared = with_hidden_labels_for(checked)  # M14: over the list letter view, if any
    explanations = None
    if explain:
        with _stage(timings, "explanation tables"):
            explainer = Explainer(prepared, dfa, plain, k_max=k_max,
                                  letters=action_letters_for(prepared))
            if workers > 1:
                store = TableStore(documents=_tables_in_parallel(prepared, dfa, plain, k_max,
                                                                 workers))
            else:
                explainer.prepare()
                store = TableStore(tables=explainer.tables)
            explanations = Explanations(k_max, explainer.letters, store,
                                        explainer.graph.table())
    return Artifact(
        source=source, policy=PolicyView.of(prepared), dfa=dfa,
        structural=can_reach_terminal(dfa), table=table,
        objective_labels={goal.id: goal.labels for goal in goals},
        objectives=TableStore(tables=objective_tables),
        explanations=explanations, arm=arm, game=game)


# --- the per-action tables, in parallel ---------------------------------------------------

#: What the forked workers read: (policy with hidden labels, dfa, plain table). Set in the
#: parent just before the fork, so each worker shares it copy-on-write instead of unpickling.
_SHARED: tuple | None = None

#: Each worker's edge parts, shared by the tables it builds (`symbolic.LetterQE`).
_WORKER_QE = None


def _one_table(job: tuple[str, int | None]) -> tuple[str, dict, float]:
    import time

    from ..offlineProcessor.cache import encode_table
    from ..offlineProcessor.letters import action_objective
    global _WORKER_QE
    action, k = job
    policy, dfa, plain = _SHARED
    start = time.time()
    objective = action_objective(policy, action, k)
    if _WORKER_QE is None or _WORKER_QE.policy is not policy:
        from ..offlineProcessor.symbolic import LetterQE
        _WORKER_QE = LetterQE(policy)
    done = compute_objective(policy, dfa, objective, plain=plain, letter_qe=_WORKER_QE)
    return objective.id, encode_table(done), time.time() - start


def _tables_in_parallel(prepared, dfa, table, k_max: int, workers: int) -> dict[str, dict]:
    """Every `Eventually(@A)` and `WithinK(@A, k)` table, one forked process per table.

    The tables are independent: each reads only the policy, the DFA and the plain table.
    Workers return each table encoded (z3 terms do not pickle); the artifact stores the
    documents and decodes a table on first read, as for one loaded from disk. Larger k
    first, since a `WithinK` table costs about k times an `Eventually` one.
    """
    import multiprocessing
    import sys
    import time

    global _SHARED, _WORKER_QE
    from ..offlineProcessor.letters import action_objective
    from ..offlineProcessor.objective import objective_relation
    from ..offlineProcessor.symbolic import LetterQE

    jobs = [(action, k) for k in range(k_max, 0, -1) for action in sorted(prepared.event_table)]
    jobs += [(action, None) for action in sorted(prepared.event_table)]
    # Every edge part, eliminated once here and inherited by each forked worker. The tables
    # about one action read the same labels (`WithinK` and `Eventually` alike), so one
    # relation per action names all the parts its tables can ask for.
    warm = LetterQE(prepared)
    for action in sorted(prepared.event_table):
        relation, _ = objective_relation(prepared, dfa, action_objective(prepared, action))
        warm.warm(relation)
    _WORKER_QE = warm
    _SHARED = (prepared, dfa, table)
    start = time.time()
    documents: dict[str, dict] = {}
    try:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for key, document, seconds in pool.imap_unordered(_one_table, jobs):
                documents[key] = document
                print(f"[tables] {len(documents)}/{len(jobs)} {key} {seconds:.0f} s "
                      f"(elapsed {time.time() - start:.0f} s)", file=sys.stderr, flush=True)
    finally:
        _SHARED = None
        _WORKER_QE = None
    return documents
