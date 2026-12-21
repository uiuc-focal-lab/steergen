"""The `CoReach` artifact: a table computed in one process, queried in another.

Backend-neutral on disk (spec §10.7): a JSON document whose formulas are SMT-LIB2 text. No
pickled Z3, Spot or NetworkX object ever reaches the file, so a monitor can load it without
the parser, the automaton compiler or Spot installed.

A loaded artifact is only trusted if its key matches what the caller expects. The key covers
the policy source, the format, the compiler version and the objective, so a table built for
a different policy — or by a compiler with different semantics — fails with a diagnostic
rather than answering questions about the wrong automaton.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import z3

from ..core.diagnostics import Diagnostic, DiagnosticError, Span
from ..core.sorts import PREDECLARED, Sort
from .table import SLICE_NAME, CoReachStats, CoReachTable, free_constants
from .theory_z3 import Z3Context

FORMAT = "steergen-coreach/2"
COMPILER_VERSION = "0.2.0"
E_ARTIFACT_MISMATCH = "E_ARTIFACT_MISMATCH"
E_ARTIFACT_FORMAT = "E_ARTIFACT_FORMAT"


@dataclass(frozen=True)
class ArtifactKey:
    policy_hash: str
    objective: str = "Trivial"
    format: str = FORMAT
    compiler: str = COMPILER_VERSION

    @classmethod
    def of(cls, source: str, objective: str = "Trivial") -> ArtifactKey:
        digest = hashlib.sha256(source.encode()).hexdigest()
        return cls(digest, objective)

    def as_dict(self) -> dict[str, str]:
        return {"policy_hash": self.policy_hash, "objective": self.objective,
                "format": self.format, "compiler": self.compiler}


#: The slice variables of a policy with the plain `String` id.
PLAIN_SLICE = {SLICE_NAME: PREDECLARED["String"]}


def _sort_json(sort: Sort) -> dict:
    return {"name": sort.name, "members": list(sort.members)} if sort.is_enum \
        else {"name": sort.name}


def _sort_from(data: dict) -> Sort:
    if data.get("members"):
        return Sort(data["name"], tuple(data["members"]))
    return PREDECLARED[data["name"]]


def encode_table(table: CoReachTable) -> dict:
    """A table as a JSON-able document: the entries a query can read (`served`) as SMT-LIB2,
    and their variables' sorts."""
    from .reduce import _bound_sorts

    variables: dict[str, dict] = {}
    entries = []
    bound: dict[str, dict] = {}
    for (q, mask), expr in sorted(table.served().items(),
                                  key=lambda kv: (kv[0][0], sorted(kv[0][1]))):
        for name, const in free_constants(expr).items():
            variables[name] = {"sort": _z3_sort_json(const, table)}
        for z3_sort in _bound_sorts(expr):
            if z3_sort.kind() == z3.Z3_DATATYPE_SORT:
                bound[z3_sort.name()] = _sort_json_of(z3_sort, table)
        entries.append({"q": q, "mask": sorted(mask), "smt2": expr.sexpr()})
    return {
        "objective": table.objective,
        "registers": {r: _sort_json(s) for r, s in sorted(table.sorts.items())},
        "states": list(table.states),
        "terminal": sorted(table.terminal),
        "entry": None if table.entry is None else sorted(table.entry.items()),
        "variables": variables,
        "entries": entries,
        # only for a declared id other than the plain String one, so other documents are
        # byte-for-byte what they were before tuple ids
        **({} if table.slice_sorts == PLAIN_SLICE else
           {"slice": {name: _sort_json(s) for name, s in sorted(table.slice_sorts.items())}}),
        # the enums of bound variables (the `closed` arm), which `variables` cannot name;
        # absent otherwise, likewise
        **({"bound_enums": [bound[name] for name in sorted(bound)]} if bound else {}),
        # F6: only for a game table, so a cooperative document is unchanged
        **({} if table.semantics == "coop" else {"semantics": table.semantics}),
        **({} if not table.environment else
           {"environment": {c: encode_table(t) for c, t in sorted(table.environment.items())}}),
    }


def save(table: CoReachTable, key: ArtifactKey, path: str | Path) -> None:
    document = {"key": key.as_dict(), **encode_table(table)}
    Path(path).write_text(json.dumps(document, indent=1))


def _z3_sort_json(const, table: CoReachTable) -> dict:
    """Recover a variable's project sort from its Z3 sort, via the register and enum tables."""
    return _sort_json_of(const.sort(), table)


def _sort_json_of(z3_sort, table: CoReachTable) -> dict:
    if z3_sort == z3.BoolSort():
        return {"name": "Bool"}
    if z3_sort == z3.IntSort():
        return {"name": "Int"}
    if z3_sort == z3.RealSort():
        return {"name": "Real"}
    if z3_sort == z3.StringSort():
        return {"name": "String"}
    for sort in _enum_sorts(table):
        if table.ctx.sort(sort) == z3_sort:
            return _sort_json(sort)
    raise ValueError(f"cannot serialise a variable of Z3 sort {z3_sort}")


def _enum_sorts(table: CoReachTable) -> list[Sort]:
    from .theory_z3 import _ENUM_CACHE
    return [s for s in _ENUM_CACHE if s.is_enum]


def load(path: str | Path, expected: ArtifactKey) -> CoReachTable:
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise DiagnosticError((Diagnostic(
            E_ARTIFACT_FORMAT, f"cannot read artifact: {exc}", Span.unknown(str(path))),)) \
            from exc

    found = document.get("key", {})
    if found != expected.as_dict():
        differing = sorted(k for k in expected.as_dict() if found.get(k) != expected.as_dict()[k])
        raise DiagnosticError((Diagnostic(
            E_ARTIFACT_MISMATCH,
            f"artifact was built for a different {', '.join(differing)}",
            Span.unknown(str(path)),
            ("rebuild it with compute_coreach; a stale table answers questions about the "
             "wrong automaton",)),))

    return decode_table(document, expected.objective)


def decode_table(document: dict, objective: str | None = None) -> CoReachTable:
    """The inverse of `encode_table`. Parses every entry; nothing is recomputed."""
    ctx = Z3Context()
    sorts = {r: _sort_from(s) for r, s in document["registers"].items()}
    decls: dict[str, object] = {}
    for name, info in document["variables"].items():
        sort = _sort_from(info["sort"])
        decls[name] = z3.Const(name, ctx.sort(sort))
        if sort.is_enum:
            decls.update(ctx.enum(sort)[1])
    for sort in sorts.values():
        if sort.is_enum:
            decls.update(ctx.enum(sort)[1])

    # A binder names its sort, and a sort given to the parser brings its constructors.
    named_sorts: dict[str, object] = {}
    for data in document.get("bound_enums", ()):
        sort = _sort_from(data)
        named_sorts[ctx.sort(sort).name()] = ctx.sort(sort)
        for member in ctx.enum(sort)[1]:
            decls.pop(member, None)

    entries = {}
    for entry in document["entries"]:
        parsed = z3.parse_smt2_string(f"(assert {entry['smt2']})", sorts=named_sorts,
                                      decls=decls)
        entries[(entry["q"], frozenset(entry["mask"]))] = \
            parsed[0] if len(parsed) == 1 else z3.And(*parsed)
    entry = document.get("entry")
    # a table from before tuple ids reads the plain String id
    slice_sorts = ({name: _sort_from(s) for name, s in document["slice"].items()}
                   if "slice" in document else dict(PLAIN_SLICE))
    environment = document.get("environment")
    return CoReachTable(sorts, tuple(document["states"]), entries,
                        frozenset(document["terminal"]), CoReachStats(), ctx,
                        entry=None if entry is None else {q: p for q, p in entry},
                        objective=objective or document.get("objective", "Trivial"),
                        slice_sorts=slice_sorts,
                        semantics=document.get("semantics", "coop"),
                        environment=None if environment is None else
                        {c: decode_table(d, "Trivial") for c, d in environment.items()})
