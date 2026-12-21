"""M11c — exact elimination of string existentials by automata, without Z3's string solver.

The string fragment of the language is regex membership, `==` / `!=` (against constants,
`id`, registers and other strings) and `in [...]`: no length, no concatenation, no order,
and strings never share a variable with arithmetic. So `∃w. φ`, with `φ` a conjunction in
that fragment, is decided on automata:

1. an equality `w = t` substitutes `t` for `w` (a membership of a constant is then
   decided by its DFA);
2. otherwise `φ` is `w ∈ R₁ … ∧ w ∉ S₁ … ∧ w ≠ t₁ … ∧ w ≠ t_k`. With
   `L = ⋂Rᵢ ∩ ⋂¬Sⱼ` (one automaton, `regex_dfa` intersection and complement):
   `L = ∅` gives `false`; `|L| > k` gives `true`, since `k` terms rule out at most `k`
   strings; otherwise `L = {s₁ … s_m}` and the answer is `⋁ᵢ ⋀ⱼ tⱼ ≠ sᵢ`;
3. several string variables are eliminated one at a time — the others count as terms, and
   every result stays in the fragment, so the next step applies.

The input is a Z3 formula *after* `simplify`, so the recogniser reads exactly the atoms Z3
leaves: `str.in_re`, `str.prefixof` / `str.suffixof` / `str.contains` with a constant,
string equality, and Boolean structure; regexes are read back from Z3's operators. Anything
else — or a DNF, automaton or witness set over its bound — returns `None`, and the caller
falls back to the Z3 route of `reduce.py`. So this module only ever makes elimination more
complete; it never changes what an elimination means.
"""

from __future__ import annotations

from collections.abc import Sequence

import z3

from ..core import regex_dfa as D
from . import z3walk
from .theory_z3 import string_of, string_val

#: Bounds that send a group back to the Z3 route instead of growing without limit.
MAX_CONJUNCTS = 64
MAX_WITNESSES = 16


class Unsupported(Exception):
    """An atom, regex or size outside what this pre-pass decides."""


# --- reading Z3 regexes back into `regex_dfa` terms -------------------------------------------

_ALL = D.TOP


def regex_term(expr, memo: dict | None = None) -> tuple:
    memo = {} if memo is None else memo
    key = expr.get_id()
    if key in memo:
        return memo[key]
    kind = expr.decl().kind()
    kids = expr.children()
    if kind == z3.Z3_OP_SEQ_TO_RE:
        if not z3.is_string_value(kids[0]):
            raise Unsupported("a regex built from a non-constant string")
        out = D.literal(string_of(kids[0]))
    elif kind == z3.Z3_OP_RE_RANGE:
        lo, hi = (string_of(k) if z3.is_string_value(k) else None for k in kids)
        if lo is None or hi is None or len(lo) != 1 or len(hi) != 1:
            raise Unsupported("a range whose ends are not single characters")
        out = D.char_set([(ord(lo), ord(hi))])
    elif kind == z3.Z3_OP_RE_UNION:
        out = D.union(regex_term(k, memo) for k in kids)
    elif kind == z3.Z3_OP_RE_INTERSECT:
        out = D.intersection(regex_term(k, memo) for k in kids)
    elif kind == z3.Z3_OP_RE_CONCAT:
        out = D.concat(regex_term(k, memo) for k in kids)
    elif kind == z3.Z3_OP_RE_COMPLEMENT:
        out = D.complement(regex_term(kids[0], memo))
    elif kind == z3.Z3_OP_RE_DIFF:
        out = D.intersection((regex_term(kids[0], memo),
                              D.complement(regex_term(kids[1], memo))))
    elif kind == z3.Z3_OP_RE_STAR:
        out = D.repeat(regex_term(kids[0], memo), 0, None)
    elif kind == z3.Z3_OP_RE_PLUS:
        out = D.repeat(regex_term(kids[0], memo), 1, None)
    elif kind == z3.Z3_OP_RE_OPTION:
        out = D.repeat(regex_term(kids[0], memo), 0, 1)
    elif kind == z3.Z3_OP_RE_LOOP:
        params = expr.decl().params()
        low = params[0]
        high = params[1] if len(params) > 1 else None      # one parameter: at least `low`
        out = D.repeat(regex_term(kids[0], memo), low, high)
    elif kind == z3.Z3_OP_RE_POWER:
        n = expr.decl().params()[0]
        out = D.repeat(regex_term(kids[0], memo), n, n)
    elif kind == z3.Z3_OP_RE_FULL_CHAR_SET:
        out = D.ANY
    elif kind == z3.Z3_OP_RE_FULL_SET:
        out = _ALL
    elif kind == z3.Z3_OP_RE_EMPTY_SET:
        out = D.EMPTY
    else:
        raise Unsupported(f"regex operator {expr.decl().name()}")
    memo[key] = out
    return out


# --- literals ---------------------------------------------------------------------------------
# ("in", t, term, rebuild, positive)           — t ∈ L(term), or its negation; `rebuild(t)`
#                                               is the original Z3 atom with `t` put in
# ("eq", a, b, positive)                       — a == b, or a != b
# ("other", expr)                              — an atom mentioning no eliminated variable


def _string(expr) -> bool:
    return expr.sort() == z3.StringSort()


def _literal(atom, positive: bool, names: frozenset[str], memo: dict):
    if not _mentions(atom, names):
        return ("other", atom if positive else z3.Not(atom))
    kind = atom.decl().kind() if z3.is_app(atom) else None
    kids = atom.children()

    def rebuild_on(whole):
        return lambda t: z3.substitute(atom, (whole, t))

    if kind == z3.Z3_OP_SEQ_IN_RE:
        return ("in", kids[0], regex_term(kids[1], memo), rebuild_on(kids[0]), positive)
    if kind in (z3.Z3_OP_SEQ_PREFIX, z3.Z3_OP_SEQ_SUFFIX, z3.Z3_OP_SEQ_CONTAINS):
        if kind == z3.Z3_OP_SEQ_CONTAINS:
            whole, part = kids
        else:
            part, whole = kids
        if not z3.is_string_value(part):
            raise Unsupported("a prefix/suffix/contains with a non-constant part")
        piece = D.literal(string_of(part))
        shape = {z3.Z3_OP_SEQ_PREFIX: (piece, _ALL), z3.Z3_OP_SEQ_SUFFIX: (_ALL, piece),
                 z3.Z3_OP_SEQ_CONTAINS: (_ALL, piece, _ALL)}[kind]
        return ("in", whole, D.concat(shape), rebuild_on(whole), positive)
    if z3.is_eq(atom) and _string(kids[0]):
        return ("eq", kids[0], kids[1], positive)
    length = _length_atom(atom)
    if length is not None:
        whole, term_ = length
        return ("in", whole, term_, rebuild_on(whole), positive)
    raise Unsupported(f"string atom {atom.decl().name()}")


def _length_atom(atom):
    """`len(v) ⋈ n` with a constant `n`, as a membership of `v`. Our policies have no
    length, but `simplify` writes some memberships this way (`w ∈ ε|a` becomes
    `w == "a" ∨ len(w) == 0`)."""
    if not (z3.is_eq(atom) or z3.is_le(atom) or z3.is_lt(atom) or z3.is_ge(atom)
            or z3.is_gt(atom)):
        return None
    left, right = atom.children()
    flipped = False
    if z3.is_int_value(left) and _is_length(right):
        left, right, flipped = right, left, True
    if not (_is_length(left) and z3.is_int_value(right)):
        return None
    n = right.as_long()
    op = {z3.Z3_OP_EQ: "==", z3.Z3_OP_LE: "<=", z3.Z3_OP_LT: "<", z3.Z3_OP_GE: ">=",
          z3.Z3_OP_GT: ">"}[atom.decl().kind()]
    if flipped:
        op = {"<=": ">=", "<": ">", ">=": "<=", ">": "<", "==": "=="}[op]
    low, high = {"==": (n, n), "<=": (0, n), "<": (0, n - 1), ">=": (n, None),
                 ">": (n + 1, None)}[op]
    low = max(low, 0)
    term_ = D.EMPTY if high is not None and high < low else D.repeat(D.ANY, low, high)
    return left.children()[0], term_


def _is_length(expr) -> bool:
    return z3.is_app(expr) and expr.decl().kind() == z3.Z3_OP_SEQ_LENGTH


def _mentions(expr, names: frozenset[str]) -> bool:
    """Whether `expr` mentions one of `names` (`z3walk`: each node walked once per
    elimination, however many DNF levels ask)."""
    return not z3walk.constants(expr).isdisjoint(names)


def _dnf(expr, names: frozenset[str], memo: dict, positive: bool = True) -> list[list]:
    """The formula as a list of conjunctions of literals (negation pushed to the atoms)."""
    if z3.is_true(expr) or z3.is_false(expr):
        return [[]] if z3.is_true(expr) == positive else []
    if not _mentions(expr, names):
        return [[("other", expr if positive else z3.Not(expr))]]
    if z3.is_not(expr):
        return _dnf(expr.children()[0], names, memo, not positive)
    if z3.is_distinct(expr):
        kids = expr.children()
        pairs = [z3.Not(a == b) for i, a in enumerate(kids) for b in kids[i + 1:]]
        return _dnf(z3.And(*pairs) if len(pairs) != 1 else pairs[0], names, memo, positive)
    conjunctive = z3.is_and(expr) if positive else z3.is_or(expr)
    disjunctive = z3.is_or(expr) if positive else z3.is_and(expr)
    if disjunctive:
        out: list[list] = []
        for kid in expr.children():
            out.extend(_dnf(kid, names, memo, positive))
            if len(out) > MAX_CONJUNCTS:
                raise Unsupported("too many disjuncts")
        return out
    if conjunctive:
        out = [[]]
        for kid in expr.children():
            out = [a + b for a in out for b in _dnf(kid, names, memo, positive)]
            if len(out) > MAX_CONJUNCTS:
                raise Unsupported("too many disjuncts")
        return out
    if z3.is_implies(expr) or (z3.is_eq(expr) and expr.children()[0].sort() == z3.BoolSort()):
        raise Unsupported("implication or Boolean equality over a string atom")
    return [[_literal(expr, positive, names, memo)]]


# --- elimination ------------------------------------------------------------------------------


def _same(a, b) -> bool:
    return a.eq(b)


def _substitute(conjunct: list, var, value) -> list | None:
    """`conjunct[var := value]`, folding what becomes ground. `None`: the conjunct is false."""
    out = []
    for lit in conjunct:
        if lit[0] == "in":
            _, t, term_, rebuild, positive = lit
            t = value if _same(t, var) else t
            if z3.is_string_value(t):
                if D.build_term(term_).matches(string_of(t)) != positive:
                    return None
                continue
            out.append(("in", t, term_, rebuild, positive))
        elif lit[0] == "eq":
            _, a, b, positive = lit
            a = value if _same(a, var) else a
            b = value if _same(b, var) else b
            if _same(a, b):
                if not positive:
                    return None
                continue
            if z3.is_string_value(a) and z3.is_string_value(b):
                if (string_of(a) == string_of(b)) != positive:
                    return None
                continue
            out.append(("eq", a, b, positive))
        else:
            out.append(lit)
    return out


def _eliminate_one(conjunct: list, var) -> list[list]:
    """`∃var. conjunct` as a DNF over the other constants."""
    for lit in conjunct:
        if lit[0] == "eq" and lit[3] and (_same(lit[1], var) != _same(lit[2], var)):
            value = lit[2] if _same(lit[1], var) else lit[1]
            reduced = _substitute(conjunct, var, value)
            return [] if reduced is None else [reduced]
    memberships, excluded, rest = [], [], []
    for lit in conjunct:
        if lit[0] == "in" and _same(lit[1], var):
            memberships.append(lit[2] if lit[4] else D.complement(lit[2]))
        elif lit[0] == "eq" and (_same(lit[1], var) or _same(lit[2], var)):
            other = lit[2] if _same(lit[1], var) else lit[1]
            if _same(other, var):
                if not lit[3]:
                    return []                              # w != w
                continue
            excluded.append(other)                         # a disequality (positive ones gone)
        else:
            rest.append(lit)
    language = D.intersection(memberships) if memberships else D.TOP
    try:
        dfa = D.build_term(language)
    except D.RegexTooLarge as err:
        raise Unsupported(str(err)) from None
    distinct: list = []
    for t in excluded:
        if not any(_same(t, u) for u in distinct):
            distinct.append(t)
    k = len(distinct)
    size = D.count_upto(dfa, k + 1)
    if size == 0:
        return []
    if size > k:
        return [rest]
    if size > MAX_WITNESSES:
        raise Unsupported("too many witness strings")
    out = []
    for text in D.strings(dfa, size):
        value = string_val(text)
        extended = _substitute(rest + [("eq", t, value, False) for t in distinct], var, value)
        if extended is not None:
            out.append(extended)
    return out


def _to_z3(conjunct: list):
    parts = []
    for lit in conjunct:
        if lit[0] == "other":
            parts.append(lit[1])
        elif lit[0] == "eq":
            atom = lit[1] == lit[2]
            parts.append(atom if lit[3] else z3.Not(atom))
        else:
            _, t, _term, rebuild, positive = lit
            atom = rebuild(t)
            parts.append(atom if positive else z3.Not(atom))
    return z3.And(*parts) if parts else z3.BoolVal(True)


def eliminate(expr, variables: Sequence) -> z3.BoolRef | None:
    """`∃variables. expr` without the quantifier, when every variable is a string and every
    atom mentioning one is in the fragment; otherwise `None` (the caller uses Z3)."""
    string = z3.StringSort()
    if not variables or not all(v.sort() == string for v in variables):
        return None
    names = frozenset(v.decl().name() for v in variables)
    memo: dict = {}
    with z3walk.shared():
        return _eliminate_all(expr, variables, names, memo)


def _eliminate_all(expr, variables: Sequence, names: frozenset[str], memo: dict):
    try:
        dnf = _dnf(expr, names, memo)
        for var in variables:
            following: list[list] = []
            for conjunct in dnf:
                following.extend(_eliminate_one(conjunct, var))
                if len(following) > MAX_CONJUNCTS:
                    raise Unsupported("too many disjuncts")
            dnf = following
        result = z3.simplify(z3.Or(*(_to_z3(c) for c in dnf))) if dnf else z3.BoolVal(False)
    except Unsupported:
        return None
    return None if _mentions(result, names) else result
