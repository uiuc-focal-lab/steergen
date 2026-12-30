"""Regex membership by a DFA built from our own regex AST — linear time, one meaning.

Concrete matching used Python's `re`, a backtracking engine: `re"(a|a)*b"` against 30 `a`s
takes seconds, and the string being matched is the model's output. A DFA reads each
character once, whatever the pattern. It is built here from the same AST that
`theory_z3.regex` lowers to Z3, so the language has one definition, owned by this project;
the differential tests hold Python's `re` and Z3 to it.

**Construction.** Brzozowski derivatives over a finite alphabet of *character classes*: the
code-point line is cut at every boundary a `ReChar` or `ReClass` of the pattern mentions, so
all characters in one interval behave identically and one representative stands for them.
Terms are kept in a normal form (unions flattened, deduplicated and unordered;
concatenations flattened; `∅` and `ε` absorbed), which makes the set of derivatives finite.
Bounded repeats are derived directly, `d(r{m,n}) = d(r)·r{m-1,n-1}`, never unrolled.

A pattern whose DFA would exceed `MAX_STATES` is refused when the policy is checked
(`RegexTooLarge`), rather than blowing up in memory; none of the shipped policies is close.

**Where DFAs come from.** `dfa_of(regex)` builds once per pattern and caches. A loaded
artifact `install`s the DFAs it stores, so the online process builds none.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .regex import (
    ReAny,
    ReChar,
    ReClass,
    ReConcat,
    ReEpsilon,
    Regex,
    RegexSyntaxError,
    ReRepeat,
    ReUnion,
)

#: One past the largest code point.
LIMIT = 0x110000
MAX_STATES = 4096


class RegexTooLarge(RegexSyntaxError):
    """The pattern is regular, but its DFA would be unreasonably large."""


@dataclass(frozen=True)
class RegexDFA:
    """Start state 0. `starts[i]` is the first code point of interval `i`; interval `i`
    belongs to alphabet class `classes[i]`; `delta[q][c]` is the next state."""

    starts: tuple[int, ...]
    classes: tuple[int, ...]
    delta: tuple[tuple[int, ...], ...]
    accepting: frozenset[int]
    #: States from which no accepting state is reachable: matching stops there.
    dead: frozenset[int]

    def symbol(self, char: str) -> int:
        return self.classes[bisect_right(self.starts, ord(char)) - 1]

    def matches(self, text: str) -> bool:
        q = 0
        delta, dead, symbol = self.delta, self.dead, self.symbol
        if q in dead:
            return False
        for char in text:
            q = delta[q][symbol(char)]
            if q in dead:
                return False
        return q in self.accepting

    @property
    def size(self) -> int:
        return len(self.delta)

    def to_json(self) -> dict:
        return {"starts": list(self.starts), "classes": list(self.classes),
                "delta": [list(row) for row in self.delta],
                "accepting": sorted(self.accepting), "dead": sorted(self.dead)}

    @classmethod
    def from_json(cls, data: dict) -> RegexDFA:
        dfa = cls(tuple(data["starts"]), tuple(data["classes"]),
                  tuple(tuple(row) for row in data["delta"]),
                  frozenset(data["accepting"]), frozenset(data["dead"]))
        width = max(dfa.classes, default=-1) + 1
        if (not dfa.starts or dfa.starts[0] != 0 or len(dfa.starts) != len(dfa.classes)
                or any(len(row) != width for row in dfa.delta)
                or any(not 0 <= t < len(dfa.delta) for row in dfa.delta for t in row)):
            raise ValueError("not a well-formed regex DFA")
        return dfa


# --- normal-form terms ---------------------------------------------------------------------
# ("empty",) | ("eps",) | ("set", ranges) | ("cat", tuple) | ("alt", frozenset)
# | ("and", frozenset) | ("not", term) | ("rep", term, low, high|None)
#
# A set is a tuple of disjoint, sorted, non-adjacent half-open code-point ranges, so sets
# from different patterns can be combined and one alphabet cut for all of them (M11c).
# `and` and `not` are intersection and complement (relative to all strings); derivatives
# extend to them directly, which is what lets one automaton decide a conjunction of
# memberships and non-memberships.

EMPTY = ("empty",)
EPS = ("eps",)
EVERY = ((0, LIMIT),)
ANY = ("set", EVERY)
TOP = ("rep", ANY, 0, None)                                # Σ*


def _ranges(pairs) -> tuple[tuple[int, int], ...]:
    merged: list[list[int]] = []
    for lo, hi in sorted(pairs):
        if lo >= hi:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return tuple((lo, hi) for lo, hi in merged)


def _complement_ranges(ranges) -> tuple[tuple[int, int], ...]:
    out, at = [], 0
    for lo, hi in ranges:
        if at < lo:
            out.append((at, lo))
        at = hi
    if at < LIMIT:
        out.append((at, LIMIT))
    return tuple(out)


def _intersect_ranges(a, b) -> tuple[tuple[int, int], ...]:
    return _complement_ranges(_ranges(_complement_ranges(a) + _complement_ranges(b)))


def char_set(pairs) -> tuple:
    """A set term from inclusive `(lo, hi)` code points; `EMPTY` if it has none."""
    ranges = _ranges((lo, hi + 1) for lo, hi in pairs)
    return ("set", ranges) if ranges else EMPTY


def _in(code: int, ranges) -> bool:
    i = bisect_right([lo for lo, _ in ranges], code) - 1
    return i >= 0 and code < ranges[i][1]


def _alt(terms) -> tuple:
    flat: set = set()
    chars: list = []
    for t in terms:
        for u in (t[1] if t[0] == "alt" else (t,)):
            if u[0] == "set":
                chars.extend(u[1])
            elif u != EMPTY:
                flat.add(u)
    if chars:
        flat.add(("set", _ranges(chars)))
    if TOP in flat:
        return TOP
    if not flat:
        return EMPTY
    if len(flat) == 1:
        return next(iter(flat))
    return ("alt", frozenset(flat))


def _and(terms) -> tuple:
    flat: set = set()
    chars = None
    for t in terms:
        for u in (t[1] if t[0] == "and" else (t,)):
            if u == EMPTY:
                return EMPTY
            if u == TOP:
                continue
            if u[0] == "set":
                chars = u[1] if chars is None else _intersect_ranges(chars, u[1])
                if not chars:
                    return EMPTY
            else:
                flat.add(u)
    if chars is not None:
        if EPS in flat:
            return EMPTY                                   # one character is never ε
        flat.add(("set", chars))
    if not flat:
        return TOP
    if len(flat) == 1:
        return next(iter(flat))
    return ("and", frozenset(flat))


def _not(t: tuple) -> tuple:
    if t[0] == "not":
        return t[1]
    if t == EMPTY:
        return TOP
    if t == TOP:
        return EMPTY
    return ("not", t)


def _cat(terms) -> tuple:
    flat: list = []
    for t in terms:
        if t == EMPTY:
            return EMPTY
        if t == EPS:
            continue
        flat.extend(t[1] if t[0] == "cat" else (t,))
    if not flat:
        return EPS
    return flat[0] if len(flat) == 1 else ("cat", tuple(flat))


def _rep(body: tuple, low: int, high: int | None) -> tuple:
    if high is not None and high < low:
        return EMPTY
    if high == 0 or body == EPS:
        return EPS
    if body == EMPTY:
        return EPS if low == 0 else EMPTY
    if _nullable(body):
        low = 0
    if (low, high) == (1, 1):
        return body
    if body[0] == "rep" and body[2] == 0 and body[3] is None and low <= 1 and high is None:
        return body                                        # (r*)* = (r*)+ = r*
    return ("rep", body, low, high)


def _nullable(t: tuple) -> bool:
    kind = t[0]
    if kind == "eps":
        return True
    if kind in ("empty", "set"):
        return False
    if kind == "cat":
        return all(_nullable(u) for u in t[1])
    if kind == "alt":
        return any(_nullable(u) for u in t[1])
    if kind == "and":
        return all(_nullable(u) for u in t[1])
    if kind == "not":
        return not _nullable(t[1])
    return t[2] == 0 or _nullable(t[1])                    # rep


def _derive(t: tuple, c: int, memo: dict) -> tuple:
    key = (t, c)
    if key in memo:
        return memo[key]
    kind = t[0]
    if kind in ("empty", "eps"):
        out = EMPTY
    elif kind == "set":
        out = EPS if _in(c, t[1]) else EMPTY
    elif kind == "alt":
        out = _alt(_derive(u, c, memo) for u in t[1])
    elif kind == "and":
        out = _and(_derive(u, c, memo) for u in t[1])
    elif kind == "not":
        out = _not(_derive(t[1], c, memo))
    elif kind == "cat":
        head, rest = t[1][0], _cat(t[1][1:])
        out = _cat((_derive(head, c, memo), rest))
        if _nullable(head):
            out = _alt((out, _derive(rest, c, memo)))
    else:                                                  # rep
        body, low, high = t[1], t[2], t[3]
        after = _rep(body, max(low - 1, 0), None if high is None else high - 1)
        out = _cat((_derive(body, c, memo), after))
    memo[key] = out
    return out


# --- terms from the AST, and the public combinators -----------------------------------------


def term(node: Regex) -> tuple:
    """The AST as a normal-form term."""
    if isinstance(node, ReEpsilon):
        return EPS
    if isinstance(node, ReChar):
        return char_set([(ord(node.char), ord(node.char))])
    if isinstance(node, ReAny):
        return ANY
    if isinstance(node, ReClass):
        inside = _ranges((ord(lo), ord(hi) + 1) for lo, hi in node.ranges)
        chars = _complement_ranges(inside) if node.negated else inside
        return ("set", chars) if chars else EMPTY
    if isinstance(node, ReConcat):
        return _cat(term(p) for p in node.parts)
    if isinstance(node, ReUnion):
        return _alt(term(o) for o in node.options)
    if isinstance(node, ReRepeat):
        return _rep(term(node.body), node.low, node.high)
    raise AssertionError(f"unhandled regex node {node!r}")


def literal(text: str) -> tuple:
    return _cat(char_set([(ord(ch), ord(ch))]) for ch in text)


union, intersection, complement, concat = _alt, _and, _not, _cat


def repeat(body: tuple, low: int, high: int | None) -> tuple:
    return _rep(body, low, high)


# --- the automaton ------------------------------------------------------------------------


def _sets(t: tuple, out: list, seen: set) -> None:
    if t in seen:
        return
    seen.add(t)
    kind = t[0]
    if kind == "set":
        out.append(t[1])
    elif kind == "cat":
        for u in t[1]:
            _sets(u, out, seen)
    elif kind in ("alt", "and"):
        for u in t[1]:
            _sets(u, out, seen)
    elif kind in ("not", "rep"):
        _sets(t[1], out, seen)


def build(node: Regex, *, max_states: int = MAX_STATES) -> RegexDFA:
    """The DFA of a pattern (states are distinct derivatives up to normal form)."""
    return build_term(term(node), max_states=max_states)


def build_term(start: tuple, *, max_states: int = MAX_STATES) -> RegexDFA:
    """The DFA of a term. The alphabet is cut at every boundary of every set in it, and
    intervals that all those sets treat alike are one class — which is exact, because every
    set a derivative produces is a union or intersection of these."""
    sets: list = []
    _sets(start, sets, set())
    cuts = {0}
    for ranges in sets:
        for lo, hi in ranges:
            cuts.update((lo, hi))
    starts = tuple(sorted(c for c in cuts if c < LIMIT))
    signature = [tuple(i for i, ranges in enumerate(sets) if _in(code, ranges))
                 for code in starts]
    by_signature: dict[tuple, int] = {}
    interval_class = tuple(by_signature.setdefault(sig, len(by_signature)) for sig in signature)
    representative: dict[int, int] = {}
    for interval, cls in enumerate(interval_class):
        representative.setdefault(cls, starts[interval])
    width = len(by_signature)

    states: dict[tuple, int] = {start: 0}
    order = [start]
    rows: list[tuple[int, ...]] = []
    memo: dict = {}
    for current in order:                                  # grows while iterating
        row = []
        for cls in range(width):
            nxt = _derive(current, representative[cls], memo)
            if nxt not in states:
                if len(states) >= max_states:
                    raise RegexTooLarge(
                        f"this pattern needs more than {max_states} automaton states; "
                        f"simplify it (large bounded repeats and many overlapping "
                        f"alternatives multiply states)")
                states[nxt] = len(order)
                order.append(nxt)
            row.append(states[nxt])
        rows.append(tuple(row))
    accepting = frozenset(i for i, t in enumerate(order) if _nullable(t))
    return RegexDFA(starts, interval_class, tuple(rows), accepting,
                    _dead(rows, accepting))


def _dead(rows, accepting: frozenset[int]) -> frozenset[int]:
    back: dict[int, set[int]] = {q: set() for q in range(len(rows))}
    for q, row in enumerate(rows):
        for t in row:
            back[t].add(q)
    alive = set(accepting)
    stack = list(accepting)
    while stack:
        for p in back[stack.pop()]:
            if p not in alive:
                alive.add(p)
                stack.append(p)
    return frozenset(q for q in range(len(rows)) if q not in alive)


# --- counting and enumerating a language --------------------------------------------------

#: One past the largest character Z3's strings hold (its default Unicode range). Counting
#: and witnesses use this range, so a string we produce is one Z3 can represent.
Z3_LIMIT = 0x30000


def _class_ranges(dfa: RegexDFA) -> list[list[tuple[int, int]]]:
    out: list[list[tuple[int, int]]] = [[] for _ in range(max(dfa.classes) + 1)]
    bounds = (*dfa.starts[1:], LIMIT)
    for i, cls in enumerate(dfa.classes):
        lo, hi = dfa.starts[i], min(bounds[i], Z3_LIMIT)
        if lo < hi:
            out[cls].append((lo, hi))
    return out


def count_upto(dfa: RegexDFA, cap: int) -> int:
    """`min(|L|, cap)`. Infinite iff a live cycle exists (every state is reachable)."""
    if 0 in dfa.dead:
        return 0
    sizes = [sum(hi - lo for lo, hi in r) for r in _class_ranges(dfa)]
    colour: dict[int, int] = {}                            # 1 on the stack, 2 done
    counts: dict[int, int] = {}

    def visit(q: int) -> int | None:                       # None: a live cycle
        colour[q] = 1
        total = 1 if q in dfa.accepting else 0
        for cls, t in enumerate(dfa.delta[q]):
            if t in dfa.dead or sizes[cls] == 0:
                continue
            if colour.get(t) == 1:
                return None
            if colour.get(t) != 2:
                if visit(t) is None:
                    return None
            total = min(cap, total + sizes[cls] * counts[t])
        colour[q] = 2
        counts[q] = total
        return total

    found = visit(0)
    return cap if found is None else found


def strings(dfa: RegexDFA, limit: int) -> list[str]:
    """Up to `limit` strings of the language, shortest first (smallest characters first).

    Meant for a language already counted as small (`count_upto(dfa, limit + 1) <= limit`):
    then every live prefix of a given length extends to a different string, so no level
    holds more than `limit` of them and nothing is cut off."""
    if 0 in dfa.dead:
        return []
    ranges = _class_ranges(dfa)
    out: list[str] = []
    frontier: list[tuple[int, str]] = [(0, "")]
    while frontier and len(out) < limit:
        following: list[tuple[int, str]] = []
        for q, text in frontier:
            if q in dfa.accepting:
                out.append(text)
                if len(out) == limit:
                    return out
            for cls, t in enumerate(dfa.delta[q]):
                if t in dfa.dead:
                    continue
                for lo, hi in ranges[cls]:
                    for code in range(lo, min(hi, lo + limit)):
                        following.append((t, text + chr(code)))
        frontier = following
    return out


# --- the cache -----------------------------------------------------------------------------

_CACHE: dict[Regex, RegexDFA] = {}


def dfa_of(node: Regex) -> RegexDFA:
    """The DFA for `node`, built on first use (or installed from an artifact)."""
    dfa = _CACHE.get(node)
    if dfa is None:
        dfa = _CACHE[node] = build(node)
    return dfa


def install(node: Regex, dfa: RegexDFA) -> None:
    """Use a stored DFA for `node`; a loaded artifact calls this for every pattern."""
    _CACHE[node] = dfa


def cached(node: Regex) -> bool:
    return node in _CACHE
