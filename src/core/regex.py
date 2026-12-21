"""A deliberately regular regex sublanguage.

Only genuinely regular constructs are accepted, because the pattern must compile to a DFA
(for the membership abstraction) as well as to a Z3 regular expression. Backreferences and
lookaround are not regular and are rejected; anchors are rejected because matching is
full-string, which makes them meaningless rather than merely redundant.
"""

from __future__ import annotations

from dataclasses import dataclass


class RegexSyntaxError(ValueError):
    """Raised with a human-readable reason; the caller attaches the span and error code."""


@dataclass(frozen=True)
class ReEpsilon:
    pass


@dataclass(frozen=True)
class ReChar:
    char: str


@dataclass(frozen=True)
class ReAny:
    pass


@dataclass(frozen=True)
class ReClass:
    ranges: tuple[tuple[str, str], ...]
    negated: bool


@dataclass(frozen=True)
class ReConcat:
    parts: tuple[Regex, ...]


@dataclass(frozen=True)
class ReUnion:
    options: tuple[Regex, ...]


@dataclass(frozen=True)
class ReRepeat:
    body: Regex
    low: int
    high: int | None  # None = unbounded


Regex = ReEpsilon | ReChar | ReAny | ReClass | ReConcat | ReUnion | ReRepeat

_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "f": "\f", "v": "\v", "0": "\0"}
_CLASS_SHORTHAND = {
    "d": ((("0", "9"),), False),
    "D": ((("0", "9"),), True),
    "w": ((("a", "z"), ("A", "Z"), ("0", "9"), ("_", "_")), False),
    "W": ((("a", "z"), ("A", "Z"), ("0", "9"), ("_", "_")), True),
    "s": (((" ", " "), ("\t", "\t"), ("\n", "\n"), ("\r", "\r"), ("\f", "\f")), False),
    "S": (((" ", " "), ("\t", "\t"), ("\n", "\n"), ("\r", "\r"), ("\f", "\f")), True),
}


class _Parser:
    def __init__(self, src: str) -> None:
        self.src = src
        self.i = 0

    def peek(self) -> str | None:
        return self.src[self.i] if self.i < len(self.src) else None

    def take(self) -> str:
        c = self.src[self.i]
        self.i += 1
        return c

    def parse(self) -> Regex:
        node = self.union()
        if self.i != len(self.src):
            raise RegexSyntaxError(f"unexpected {self.src[self.i]!r} at offset {self.i}")
        return node

    def union(self) -> Regex:
        options = [self.concat()]
        while self.peek() == "|":
            self.take()
            options.append(self.concat())
        return options[0] if len(options) == 1 else ReUnion(tuple(options))

    def concat(self) -> Regex:
        parts: list[Regex] = []
        while (c := self.peek()) is not None and c not in "|)":
            parts.append(self.repeat())
        if not parts:
            return ReEpsilon()
        return parts[0] if len(parts) == 1 else ReConcat(tuple(parts))

    def repeat(self) -> Regex:
        node = self.atom()
        quantified = False
        while (c := self.peek()) is not None and c in "*+?{":
            if c == "{":
                save = self.i
                bounds = self._bounds()
                if bounds is None:  # a literal '{'
                    self.i = save
                    break
                low, high = bounds
            else:
                self.take()
                low, high = {"*": (0, None), "+": (1, None), "?": (0, 1)}[c]
            if quantified:
                # `a**` and `a*?` are rejected, as Python's `re` rejects them: the first is
                # redundant and the second is a lazy quantifier, which we do not support.
                # Rejecting keeps our accepted language identical to the `re` oracle's.
                raise RegexSyntaxError(
                    f"{c!r} directly after a quantifier is not supported; "
                    "group the repeated part explicitly"
                )
            node = ReRepeat(node, low, high)
            quantified = True
        return node

    def _bounds(self) -> tuple[int, int | None] | None:
        self.take()  # '{'
        digits = ""
        while (c := self.peek()) is not None and c.isdigit():
            digits += self.take()
        if not digits:
            return None
        low = int(digits)
        if self.peek() == "}":
            self.take()
            return low, low
        if self.peek() != ",":
            return None
        self.take()
        digits2 = ""
        while (c := self.peek()) is not None and c.isdigit():
            digits2 += self.take()
        if self.peek() != "}":
            return None
        self.take()
        return low, (int(digits2) if digits2 else None)

    def atom(self) -> Regex:
        c = self.take()
        if c == "(":
            if self.peek() == "?":
                raise RegexSyntaxError(
                    "group extensions '(?...)' are not supported; lookaround is not regular"
                )
            node = self.union()
            if self.peek() != ")":
                raise RegexSyntaxError("unclosed '('")
            self.take()
            return node
        if c == "[":
            return self._char_class()
        if c == ".":
            return ReAny()
        if c in "^$":
            raise RegexSyntaxError(
                f"anchor {c!r} is not accepted: matching is full-string, so anchors are implicit"
            )
        if c in "*+?":
            raise RegexSyntaxError(f"nothing to repeat before {c!r}")
        if c == ")":
            raise RegexSyntaxError("unmatched ')'")
        if c == "\\":
            return self._escape()
        return ReChar(c)

    def _escape(self) -> Regex:
        if self.i >= len(self.src):
            raise RegexSyntaxError("pattern ends with a backslash")
        e = self.take()
        if e.isdigit() and e != "0":
            raise RegexSyntaxError(f"backreference '\\{e}' is not regular")
        if e in _CLASS_SHORTHAND:
            ranges, negated = _CLASS_SHORTHAND[e]
            return ReClass(ranges, negated)
        if e in ("b", "B", "A", "Z"):
            raise RegexSyntaxError(f"'\\{e}' is a zero-width assertion, not a regular construct")
        return ReChar(_ESCAPES.get(e, e))

    def _char_class(self) -> Regex:
        negated = False
        if self.peek() == "^":
            self.take()
            negated = True
        ranges: list[tuple[str, str]] = []
        first = True
        while True:
            c = self.peek()
            if c is None:
                raise RegexSyntaxError("unclosed '['")
            if c == "]" and not first:
                self.take()
                break
            first = False
            lo = self.take()
            if lo == "\\":
                if self.i >= len(self.src):
                    raise RegexSyntaxError("pattern ends with a backslash")
                e = self.take()
                if e in _CLASS_SHORTHAND:
                    sub, sub_neg = _CLASS_SHORTHAND[e]
                    if sub_neg:
                        raise RegexSyntaxError(f"'\\{e}' cannot appear inside a character class")
                    ranges.extend(sub)
                    continue
                lo = _ESCAPES.get(e, e)
            if self.peek() == "-" and self.i + 1 < len(self.src) and self.src[self.i + 1] != "]":
                self.take()
                hi = self.take()
                if hi == "\\":
                    hi = _ESCAPES.get(self.take(), self.src[self.i - 1])
                if ord(hi) < ord(lo):
                    raise RegexSyntaxError(f"reversed range {lo!r}-{hi!r}")
                ranges.append((lo, hi))
            else:
                ranges.append((lo, lo))
        if not ranges:
            raise RegexSyntaxError("empty character class")
        return ReClass(tuple(ranges), negated)


def parse_regex(pattern: str) -> Regex:
    """Parse a policy regex literal. Raises `RegexSyntaxError` with a readable reason."""
    return _Parser(pattern).parse()


# --- rendering and concrete matching --------------------------------------------

_RE_SPECIAL = ".^$*+?{}[]\\|()"


def _escape_char(c: str) -> str:
    return "\\" + c if c in _RE_SPECIAL else c


def _escape_class_char(c: str) -> str:
    return "\\" + c if c in "^]\\-" else c


def to_python_pattern(node: Regex) -> str:
    """Render to a Python `re` pattern with the same language, for full-match use.

    No longer used for matching (that is `regex_dfa`); it is the third, independent
    reading of a pattern that the differential tests hold the DFA and Z3 to.
    """
    if isinstance(node, ReEpsilon):
        return ""
    if isinstance(node, ReChar):
        return _escape_char(node.char)
    if isinstance(node, ReAny):
        return "[\\s\\S]"  # `.` in our language matches newlines too
    if isinstance(node, ReClass):
        body = "".join(
            _escape_class_char(lo) if lo == hi
            else f"{_escape_class_char(lo)}-{_escape_class_char(hi)}"
            for lo, hi in node.ranges
        )
        return f"[{'^' if node.negated else ''}{body}]"
    if isinstance(node, ReConcat):
        return "".join(_group(p) for p in node.parts)
    if isinstance(node, ReUnion):
        return "(?:" + "|".join(to_python_pattern(o) for o in node.options) + ")"
    if isinstance(node, ReRepeat):
        body = _group(node.body)
        if (node.low, node.high) == (0, None):
            return body + "*"
        if (node.low, node.high) == (1, None):
            return body + "+"
        if (node.low, node.high) == (0, 1):
            return body + "?"
        if node.high is None:
            return body + f"{{{node.low},}}"
        if node.low == node.high:
            return body + f"{{{node.low}}}"
        return body + f"{{{node.low},{node.high}}}"
    raise AssertionError(f"unhandled regex node {node!r}")


def _group(node: Regex) -> str:
    rendered = to_python_pattern(node)
    if rendered == "":
        return "(?:)"            # `a()*` is `a`, not `a*`
    if isinstance(node, (ReChar, ReAny, ReClass, ReUnion)) or len(rendered) <= 1:
        return rendered
    return f"(?:{rendered})"


def matches(node: Regex, text: str) -> bool:
    """Full-string membership, by the pattern's DFA (`regex_dfa`): linear in `text` for
    every pattern. Python's `re` backtracks, and `text` is the model's output."""
    from .regex_dfa import dfa_of

    return dfa_of(node).matches(text)
