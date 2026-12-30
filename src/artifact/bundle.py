"""The artifact: everything the online phase needs, computed once offline (plan M10).

```text
policy source ──build (offline: parser, Spot, Z3)──> Artifact ──save──> artifact.json
                                                                           │
                     monitor / explainer  <──open (online: Z3 only)──── load
```

One versioned JSON document. It holds

* the **policy view**: sorts, registers, event schemas, labels (hidden `@A` ones included),
  `AP_Phi`, and the formula as text;
* the **automaton**: states, guards as JSON, accepting and terminal states, and the
  structural set S4 reads;
* the **tables**: the plain `CoReach` table, each registered objective's table, and M9c's
  tables for every action — `Eventually(@A)` and `WithinK(@A, k)` for `k = 1..k_max`;
* the **letters map** and the **structural obligations** of every state;
* the **regex automata**: a DFA for every pattern the policy matches (`core.regex_dfa`).

Loading derives nothing. The only work left is parsing: the policy view and the automaton
when loaded, and each table's SMT-LIB2 entries the first time that table is read — so a
monitor that never explains never parses the M9c tables.

An artifact is trusted only if its format and compiler version are the ones this code reads,
and — when the caller has the source — if it was built from that source. Anything else is
`E_ARTIFACT_FORMAT` / `E_ARTIFACT_MISMATCH`, never a silent answer about the wrong policy.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ..core.dfa import SymbolicDFA
from ..core.diagnostics import Diagnostic, DiagnosticError, Span
from ..core.policy import PolicyView
from ..explain.obligations import Obligations
from ..offlineProcessor.cache import (
    COMPILER_VERSION,
    E_ARTIFACT_FORMAT,
    E_ARTIFACT_MISMATCH,
    decode_table,
    encode_table,
)
from ..offlineProcessor.letters import ActionLetters
from ..offlineProcessor.table import CoReachTable
from . import codec

FORMAT = "steergen-artifact/3"


def policy_hash(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


#: M14: an artifact with list persistent variables is marked in its compiler string, so a
#: loader from before lists refuses it instead of reading it as a list-free policy. F3 changed
#: what an append means (duplicates take a slot) and added `len`/`last`/`prev`, so the mark
#: changed too: a list artifact built with set semantics is refused, not misread.
LISTS_SUFFIX = "+lists-f3"
#: Measurement arms: quantifiers eliminated (the default, what every run uses), or kept
#: (`build.assemble`). A kept arm is marked the same way, so a loader from before the arms
#: refuses it; the default has no suffix, so its artifacts keep their key.
QE, NO_QE, CLOSED = "qe", "noqe", "closed"
ARMS = (QE, NO_QE, CLOSED)
ARM_SUFFIX = {QE: "", NO_QE: "+noqe", CLOSED: "+closed"}


def compiler_for(uses_lists: bool, arm: str = QE) -> str:
    return COMPILER_VERSION + (LISTS_SUFFIX if uses_lists else "") + ARM_SUFFIX[arm]


class TableStore(Mapping[str, CoReachTable]):
    """Tables by objective id, each decoded from its stored document on first read."""

    def __init__(self, documents: Mapping[str, dict] | None = None,
                 tables: Mapping[str, CoReachTable] | None = None) -> None:
        self._documents = dict(documents or {})
        self._tables: dict[str, CoReachTable] = dict(tables or {})

    def __getitem__(self, key: str) -> CoReachTable:
        if key not in self._tables:
            self._tables[key] = decode_table(self._documents[key], key)
        return self._tables[key]

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(set(self._documents) | set(self._tables)))

    def __len__(self) -> int:
        return len(set(self._documents) | set(self._tables))

    def __contains__(self, key: object) -> bool:
        return key in self._tables or key in self._documents

    @property
    def decoded(self) -> frozenset[str]:
        """The ids read so far. The laziness test watches this."""
        return frozenset(self._tables)

    def document(self, key: str) -> dict:
        return self._documents[key] if key in self._documents \
            else encode_table(self._tables[key])


@dataclass(frozen=True)
class Explanations:
    """What M9c reads: the letters map, the per-action tables and the obligations."""

    k_max: int
    letters: ActionLetters
    tables: TableStore
    obligations: Mapping[int, Obligations]


@dataclass(frozen=True)
class Artifact:
    source: str
    policy: PolicyView
    dfa: SymbolicDFA
    #: S4: states from which the automaton graph reaches a legal ending at all.
    structural: frozenset[int]
    table: CoReachTable
    #: Registered objectives: id -> the labels it reads, and its tables by id.
    objective_labels: Mapping[str, frozenset[str]] = field(default_factory=dict)
    objectives: TableStore = field(default_factory=TableStore)
    #: None when built without explanations.
    explanations: Explanations | None = None
    #: How the tables treat quantifiers: `QE`, or a kept arm (`build.assemble`).
    arm: str = QE
    #: F6: the game table (agent entries, with the environment tables), when built with
    #: `semantics="game"`; then the objective and explanation tables are game tables, and
    #: `table` stays the cooperative one the guard falls back to. None otherwise.
    game: CoReachTable | None = None

    @property
    def semantics(self) -> str:
        return "coop" if self.game is None else "game"

    @property
    def policy_hash(self) -> str:
        return policy_hash(self.source)

    @property
    def key(self) -> dict:
        return {"format": FORMAT, "compiler": compiler_for(bool(self.policy.lists), self.arm),
                "policy_hash": self.policy_hash,
                **({} if self.game is None else {"semantics": "game"})}

    def task_block(self, actions: tuple[str, ...] | None = None, **kwargs) -> str:
        """The wire contract for a task prompt, with the policy source shown."""
        from ..ingest import task_block
        return task_block(self.policy, actions, source=self.source, **kwargs)

    def summary(self) -> dict:
        ex = self.explanations
        return {
            "policy": self.policy.name, "policy_hash": self.policy_hash[:12],
            "states": len(self.dfa.states), "registers": len(self.policy.registers),
            "actions": sorted(self.policy.event_table),
            "entries": len(self.table.entries),
            "objectives": sorted(self.objectives),
            "explanations": None if ex is None else {
                "k_max": ex.k_max, "tables": len(ex.tables)},
            **({} if self.arm == QE else {"arm": self.arm}),
            **({} if self.game is None else {"semantics": "game"}),
        }


# --- save ---------------------------------------------------------------------------------


def to_document(artifact: Artifact) -> dict:
    ex = artifact.explanations
    return {
        "key": artifact.key,
        "source": artifact.source,
        "policy": codec.view_to(artifact.policy),
        "regexes": codec.regexes_to(artifact.policy),
        "dfa": codec.dfa_to(artifact.dfa, artifact.structural),
        "table": encode_table(artifact.table),
        **({} if artifact.game is None else {"game": encode_table(artifact.game)}),
        "objectives": {name: {"labels": sorted(artifact.objective_labels[name]),
                              "table": artifact.objectives.document(name)}
                       for name in artifact.objectives},
        "explanations": None if ex is None else {
            "k_max": ex.k_max,
            "letters": codec.letters_to(ex.letters),
            "obligations": codec.obligations_to(ex.obligations),
            "tables": {name: ex.tables.document(name) for name in ex.tables},
        },
    }


def save(artifact: Artifact, path: str | Path) -> None:
    Path(path).write_text(json.dumps(to_document(artifact), separators=(",", ":")))


# --- load ---------------------------------------------------------------------------------


def _error(code: str, message: str, path, *notes: str) -> DiagnosticError:
    return DiagnosticError((Diagnostic(code, message, Span.unknown(str(path)), notes),))


def from_document(document: dict, *, source: str | None = None,
                  where: str = "<artifact>") -> Artifact:
    key = document.get("key") if isinstance(document, dict) else None
    if not isinstance(key, dict) or key.get("format") != FORMAT:
        found = key.get("format") if isinstance(key, dict) else None
        raise _error(E_ARTIFACT_FORMAT,
                     f"not a {FORMAT} document (format {found!r})", where,
                     "build it with `python -m src compile`")
    lists = bool(isinstance(document.get("policy"), dict) and document["policy"].get("lists"))
    arm = next((a for a in (NO_QE, CLOSED)
                if str(key.get("compiler")).endswith(ARM_SUFFIX[a])), QE)
    if key.get("compiler") != compiler_for(lists, arm):
        raise _error(E_ARTIFACT_MISMATCH,
                     f"artifact was built by compiler {key.get('compiler')!r}; this is "
                     f"{compiler_for(lists, arm)!r}", where,
                     "rebuild it: tables from another compiler may mean something else")
    stored = document["source"]
    if key.get("policy_hash") != policy_hash(stored):
        raise _error(E_ARTIFACT_FORMAT, "the artifact's source does not match its key",
                     where, "the file was edited after it was built")
    if source is not None and policy_hash(source) != key["policy_hash"]:
        raise _error(E_ARTIFACT_MISMATCH, "artifact was built for a different policy",
                     where, "rebuild it from this source; a stale table answers questions "
                            "about the wrong automaton")
    try:
        policy = codec.view_from(document["policy"])
        codec.regexes_from(document["regexes"])
        dfa, structural = codec.dfa_from(document["dfa"])
        table = decode_table(document["table"], "Trivial")
        game = decode_table(document["game"], "Trivial") if "game" in document else None
    except (KeyError, TypeError, ValueError) as exc:
        raise _error(E_ARTIFACT_FORMAT, f"malformed artifact: {exc}", where) from exc
    objectives = document.get("objectives") or {}
    ex = document.get("explanations")
    explanations = None
    if ex is not None:
        explanations = Explanations(
            k_max=ex["k_max"], letters=codec.letters_from(ex["letters"]),
            tables=TableStore(ex["tables"]),
            obligations=codec.obligations_from(ex["obligations"]))
    return Artifact(
        source=stored, policy=policy, dfa=dfa, structural=structural, table=table,
        objective_labels={name: frozenset(o["labels"]) for name, o in objectives.items()},
        objectives=TableStore({name: o["table"] for name, o in objectives.items()}),
        explanations=explanations, arm=arm, game=game)


def load(path: str | Path, *, source: str | None = None) -> Artifact:
    """Read an artifact. With `source`, also check it was built from exactly that text."""
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise _error(E_ARTIFACT_FORMAT, f"cannot read artifact: {exc}", path) from exc
    return from_document(document, source=source, where=str(path))
