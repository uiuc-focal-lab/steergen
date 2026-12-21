"""JSON encodings of everything an artifact stores, other than the tables.

Each `x_to` has an inverse `x_from` with `x_from(x_to(v)) == v` — equality of the frozen
dataclasses, which is what the round-trip tests assert. Nothing is pickled: every value is
plain JSON, so an artifact can be read, diffed and checked by hand, and loaded by a process
with no parser, compiler or Spot.

Sorts are written by name. The predeclared ones are fixed and every enum is listed once in
the policy view's `enums`, so a name identifies a sort within one artifact.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from ..core import theory_ast as T
from ..core.dfa import (
    GAnd,
    GFalse,
    GNot,
    GOr,
    GProp,
    GTrue,
    Guard,
    SymbolicDFA,
    SymbolicTransition,
)
from ..core.diagnostics import Span
from ..core.policy import (
    PLAIN_SLICE_KEY,
    EventLabel,
    EventSchema,
    PolicyView,
    PortSignature,
    SliceKey,
)
from ..core.ports import Port
from ..core.regex import parse_regex
from ..core.regex_dfa import RegexDFA, dfa_of, install
from ..core.sorts import PREDECLARED, Sort
from ..explain.obligations import Obligations
from ..offlineProcessor.letters import ActionLetters


class CodecError(ValueError):
    """A document that does not decode: written by something else, or edited by hand."""


# --- sorts and spans --------------------------------------------------------------------


def sort_to(sort: Sort) -> str:
    return sort.name


class Sorts:
    """Name -> sort for one artifact: the predeclared sorts plus the policy's enums."""

    def __init__(self, enums: Mapping[str, list[str]]) -> None:
        self.table = dict(PREDECLARED)
        for name, members in enums.items():
            self.table[name] = Sort(name, tuple(members))

    def __call__(self, name: str) -> Sort:
        try:
            return self.table[name]
        except KeyError:
            raise CodecError(f"unknown sort {name!r}") from None


def enums_of(view: PolicyView) -> dict[str, list[str]]:
    """Every enum the view mentions, by name."""
    found: dict[str, Sort] = {}

    def add(sort: Sort) -> None:
        if sort.is_enum:
            found[sort.name] = sort

    for _, sort in (*view.sorts, *view.registers):
        add(sort)
    for _, sort, _ in view.lists:
        add(sort)
    for _, sort in view.slice_key.fields:
        add(sort)
    for event in view.events:
        for _, sort in event.locals:
            add(sort)
        _formula_sorts(event.well_formed, add)
    for label in view.labels:
        _formula_sorts(label.when, add)
    return {name: list(sort.members) for name, sort in sorted(found.items())}


def _formula_sorts(node, add) -> None:
    if isinstance(node, (T.Var, T.Const)):
        add(node.sort)
    elif isinstance(node, T.Arith):
        _formula_sorts(node.left, add)
        _formula_sorts(node.right, add)
    elif isinstance(node, (T.Neg, T.Not)):
        _formula_sorts(node.operand, add)
    elif isinstance(node, (T.And, T.Or)):
        for operand in node.operands:
            _formula_sorts(operand, add)
    elif isinstance(node, T.Cmp):
        _formula_sorts(node.left, add)
        _formula_sorts(node.right, add)
    elif isinstance(node, T.InSet):
        _formula_sorts(node.term, add)
        for value in node.values:
            add(value.sort)
    elif isinstance(node, (T.InRegex, T.BoolVar)):
        _formula_sorts(node.term, add)
    elif isinstance(node, T.InList):
        _formula_sorts(node.term, add)
        add(node.lst.sort)
    elif isinstance(node, (T.ListLast, T.ListLen)):         # F3
        add(node.lst.sort)
        add(node.sort)


def span_to(span: Span) -> list:
    return [span.filename, span.line, span.column, span.end_line, span.end_column]


def span_from(data: list) -> Span:
    return Span(*data)


# --- the theory AST ---------------------------------------------------------------------


def _value_to(value):
    if isinstance(value, bool) or isinstance(value, (int, str)):
        return value
    if isinstance(value, Decimal):
        return {"decimal": str(value)}
    raise CodecError(f"cannot encode constant {value!r}")


def _value_from(data):
    if isinstance(data, dict):
        return Decimal(data["decimal"])
    return data


def formula_to(node) -> dict:
    """A theory term or formula as nested JSON objects, tagged by their first key."""
    if isinstance(node, T.Var):
        return {"var": node.name, "sort": sort_to(node.sort), "kind": node.kind}
    if isinstance(node, T.Const):
        return {"const": _value_to(node.value), "sort": sort_to(node.sort)}
    if isinstance(node, T.Arith):
        return {"arith": node.op, "left": formula_to(node.left),
                "right": formula_to(node.right), "sort": sort_to(node.sort)}
    if isinstance(node, T.Neg):
        return {"neg": formula_to(node.operand), "sort": sort_to(node.sort)}
    if isinstance(node, T.BoolConst):
        return {"bool": node.value}
    if isinstance(node, T.Not):
        return {"not": formula_to(node.operand)}
    if isinstance(node, T.And):
        return {"and": [formula_to(f) for f in node.operands]}
    if isinstance(node, T.Or):
        return {"or": [formula_to(f) for f in node.operands]}
    if isinstance(node, T.Cmp):
        return {"cmp": node.op, "left": formula_to(node.left),
                "right": formula_to(node.right)}
    if isinstance(node, T.InSet):
        return {"in": formula_to(node.term), "values": [formula_to(v) for v in node.values]}
    if isinstance(node, T.InRegex):
        # The pattern is the source text; the regex AST is re-parsed from it, which the
        # round-trip test checks gives back the same value.
        return {"regex": node.pattern, "term": formula_to(node.term)}
    if isinstance(node, T.BoolVar):
        return {"boolvar": formula_to(node.term)}
    if isinstance(node, T.InList):                         # M14: list channel only
        return {"inlist": formula_to(node.term), "list": formula_to(node.lst)}
    if isinstance(node, T.ListLast):                       # F3
        return {"listlast": formula_to(node.lst), "back": node.back,
                "sort": sort_to(node.sort)}
    if isinstance(node, T.ListLen):
        return {"listlen": formula_to(node.lst)}
    raise CodecError(f"cannot encode {node!r}")


def formula_from(data: dict, sorts: Sorts):
    if "var" in data:
        return T.Var(data["var"], sorts(data["sort"]), data["kind"])
    if "const" in data:
        return T.Const(_value_from(data["const"]), sorts(data["sort"]))
    if "arith" in data:
        return T.Arith(data["arith"], formula_from(data["left"], sorts),
                       formula_from(data["right"], sorts), sorts(data["sort"]))
    if "neg" in data:
        return T.Neg(formula_from(data["neg"], sorts), sorts(data["sort"]))
    if "bool" in data:
        return T.BoolConst(data["bool"])
    if "not" in data:
        return T.Not(formula_from(data["not"], sorts))
    if "and" in data:
        return T.And(tuple(formula_from(f, sorts) for f in data["and"]))
    if "or" in data:
        return T.Or(tuple(formula_from(f, sorts) for f in data["or"]))
    if "cmp" in data:
        return T.Cmp(data["cmp"], formula_from(data["left"], sorts),
                     formula_from(data["right"], sorts))
    if "in" in data:
        return T.InSet(formula_from(data["in"], sorts),
                       tuple(formula_from(v, sorts) for v in data["values"]))
    if "regex" in data:
        return T.InRegex(formula_from(data["term"], sorts), parse_regex(data["regex"]),
                         data["regex"])
    if "boolvar" in data:
        return T.BoolVar(formula_from(data["boolvar"], sorts))
    if "inlist" in data:
        return T.InList(formula_from(data["inlist"], sorts), formula_from(data["list"], sorts))
    if "listlast" in data:
        return T.ListLast(formula_from(data["listlast"], sorts), data["back"],
                          sorts(data["sort"]))
    if "listlen" in data:
        return T.ListLen(formula_from(data["listlen"], sorts))
    raise CodecError(f"not a theory node: {data!r}")


# --- regex automata ----------------------------------------------------------------------


def _regexes(node, out: dict) -> None:
    if isinstance(node, T.InRegex):
        out[node.pattern] = node.regex
    elif isinstance(node, (T.Not,)):
        _regexes(node.operand, out)
    elif isinstance(node, (T.And, T.Or)):
        for operand in node.operands:
            _regexes(operand, out)


def regexes_to(view: PolicyView) -> list:
    """Every pattern the policy matches concretely, with its DFA (`core.regex_dfa`)."""
    found: dict = {}
    for event in view.events:
        _regexes(event.well_formed, found)
    for label in view.labels:
        _regexes(label.when, found)
    return [{"pattern": pattern, "dfa": dfa_of(regex).to_json()}
            for pattern, regex in sorted(found.items())]


def regexes_from(data: list) -> None:
    """Install the stored DFAs, so the online process builds none."""
    for item in data:
        install(parse_regex(item["pattern"]), RegexDFA.from_json(item["dfa"]))


# --- the policy view --------------------------------------------------------------------


def _ports_to(signature: PortSignature) -> list:
    return [[p.mode, p.register, span_to(p.span)] for p in signature.ports]


def _ports_from(data: list) -> PortSignature:
    return PortSignature(tuple(Port(mode, register, span_from(span))
                               for mode, register, span in data))


def view_to(view: PolicyView) -> dict:
    document = {
        "name": view.name,
        "enums": enums_of(view),
        "sorts": [[name, sort_to(sort)] for name, sort in view.sorts],
        "registers": [[name, sort_to(sort)] for name, sort in view.registers],
        "events": [{"name": e.name, "ports": _ports_to(e.signature),
                    "locals": [[n, sort_to(s)] for n, s in e.locals],
                    "well_formed": formula_to(e.well_formed), "span": span_to(e.span)}
                   for e in view.events],
        "labels": [{"name": label.name, "ports": _ports_to(label.signature),
                    "matches": label.matches, "when": formula_to(label.when),
                    "span": span_to(label.span)}
                   for label in view.labels],
        "formula_propositions": sorted(view.formula_propositions),
        "formula": view.formula_text,
    }
    if view.lists:            # M14; absent otherwise, so a list-free document is unchanged
        document["lists"] = [[name, sort_to(sort), capacity]
                             for name, sort, capacity in view.lists]
    if view.sets:             # F3; absent unless a list is declared with `set`
        document["sets"] = sorted(view.sets)
    if view.slice_key != PLAIN_SLICE_KEY:      # absent for the plain String id, likewise
        document["slice_key"] = {"tuple": view.slice_key.is_tuple,
                                 "fields": [[name, sort_to(sort)]
                                            for name, sort in view.slice_key.fields]}
    if view.responses:        # F6; absent unless the policy declares a `response`
        document["responses"] = [[call, list(results)] for call, results in view.responses]
    return document


def view_from(data: dict) -> PolicyView:
    sorts = Sorts(data["enums"])
    return PolicyView(
        name=data["name"],
        sorts=tuple((name, sorts(s)) for name, s in data["sorts"]),
        registers=tuple((name, sorts(s)) for name, s in data["registers"]),
        events=tuple(EventSchema(e["name"], _ports_from(e["ports"]),
                                 tuple((n, sorts(s)) for n, s in e["locals"]),
                                 formula_from(e["well_formed"], sorts), span_from(e["span"]))
                     for e in data["events"]),
        labels=tuple(EventLabel(label["name"], _ports_from(label["ports"]), label["matches"],
                                formula_from(label["when"], sorts), span_from(label["span"]))
                     for label in data["labels"]),
        formula_propositions=frozenset(data["formula_propositions"]),
        formula_text=data["formula"],
        lists=tuple((name, sorts(s), capacity)
                    for name, s, capacity in data.get("lists", ())),
        sets=frozenset(data.get("sets", ())),
        slice_key=(SliceKey(tuple((name, sorts(s)) for name, s in data["slice_key"]["fields"]),
                            data["slice_key"]["tuple"])
                   if "slice_key" in data else PLAIN_SLICE_KEY),
        responses=tuple((call, tuple(results)) for call, results in data.get("responses", ())),
    )


# --- the automaton ----------------------------------------------------------------------


def guard_to(guard: Guard):
    """`true`, `false`, a label name, or `["not"|"and"|"or", ...]`."""
    if isinstance(guard, GTrue):
        return True
    if isinstance(guard, GFalse):
        return False
    if isinstance(guard, GProp):
        return guard.name
    if isinstance(guard, GNot):
        return ["not", guard_to(guard.operand)]
    if isinstance(guard, GAnd):
        return ["and", *(guard_to(g) for g in guard.operands)]
    if isinstance(guard, GOr):
        return ["or", *(guard_to(g) for g in guard.operands)]
    raise CodecError(f"not a guard: {guard!r}")


def guard_from(data) -> Guard:
    if data is True:
        return GTrue()
    if data is False:
        return GFalse()
    if isinstance(data, str):
        return GProp(data)
    op, *operands = data
    if op == "not":
        return GNot(guard_from(operands[0]))
    parts = tuple(guard_from(g) for g in operands)
    if op == "and":
        return GAnd(parts)
    if op == "or":
        return GOr(parts)
    raise CodecError(f"not a guard: {data!r}")


def dfa_to(dfa: SymbolicDFA, structural: frozenset[int]) -> dict:
    """The automaton, plus the facts the monitor reads per event: `Terminal` and the
    states from which the graph reaches a legal ending at all (S4)."""
    return {
        "propositions": sorted(dfa.propositions),
        "states": sorted(dfa.states),
        "initial": dfa.initial,
        "accepting": sorted(dfa.accepting),
        "transitions": [[t.source, guard_to(t.guard), t.target] for t in dfa.transitions],
        "labels": [[q, text] for q, text in dfa.labels],
        "alphabet": None if dfa.alphabet is None else [sorted(s) for s in dfa.alphabet],
        "terminal": sorted(dfa.terminal_states()),
        "structural": sorted(structural),
    }


def dfa_from(data: dict) -> tuple[SymbolicDFA, frozenset[int]]:
    dfa = SymbolicDFA(
        propositions=frozenset(data["propositions"]),
        states=frozenset(data["states"]),
        initial=data["initial"],
        accepting=frozenset(data["accepting"]),
        transitions=tuple(SymbolicTransition(s, guard_from(g), t)
                          for s, g, t in data["transitions"]),
        labels=tuple((q, text) for q, text in data["labels"]),
        alphabet=None if data.get("alphabet") is None
        else tuple(frozenset(s) for s in data["alphabet"]),
    )
    if sorted(dfa.terminal_states()) != data["terminal"]:
        raise CodecError("the stored automaton disagrees with its own Terminal set")
    return dfa, frozenset(data["structural"])


# --- the letters map and the obligations ---------------------------------------------------


def letters_to(letters: ActionLetters) -> dict:
    return {"relevant": sorted(letters.relevant),
            "letters": {action: [sorted(letter) for letter in options]
                        for action, options in sorted(letters.letters.items())}}


def letters_from(data: dict) -> ActionLetters:
    return ActionLetters(frozenset(data["relevant"]),
                         {action: tuple(frozenset(letter) for letter in options)
                          for action, options in data["letters"].items()})


def obligations_to(table: Mapping[int, Obligations]) -> list:
    return [{"state": o.state, "can_end": o.can_end, "min_dist": o.min_dist,
             "required_actions": list(o.required_actions),
             "required_labels": list(o.required_labels),
             "forbidden_actions": list(o.forbidden_actions)}
            for _, o in sorted(table.items())]


def obligations_from(data: list) -> dict[int, Obligations]:
    return {o["state"]: Obligations(o["state"], o["can_end"], o["min_dist"],
                                    tuple(o["required_actions"]), tuple(o["required_labels"]),
                                    tuple(o["forbidden_actions"]))
            for o in data}
