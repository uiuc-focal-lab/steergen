"""LLM output -> a span-carrying JSON tree.

Two stages, deliberately separate:

1. `repair` rewrites the model's raw string into strict JSON, **preserving every character
   offset** (removed text becomes spaces, newlines survive) so that spans still point into
   what the model actually wrote. Each rewrite is reported as a `W_JSON_*` diagnostic, so a
   policy harness can tell the model it emitted a code fence instead of silently tolerating
   it forever.
2. `parse` runs the strict grammar in `event_json.lark` and builds `JValue` nodes.

`json.loads` is not used. It reports one error position with no structure, it silently keeps
the last of a set of duplicate keys, and it decodes every number through `float`. All three
matter here: diagnostics are the product, a duplicated key is a silently different event,
and `Real` register values are compared exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from lark import Lark, Token, Tree
from lark.exceptions import UnexpectedInput

from ..core.diagnostics import (
    E_DUPLICATE_KEY,
    E_JSON_DEPTH,
    E_JSON_SYNTAX,
    W_JSON_COMMENT,
    W_JSON_FENCE,
    W_JSON_PY_LITERAL,
    W_JSON_TRAILING_COMMA,
    Diagnostic,
    DiagnosticError,
    Span,
)

_GRAMMAR_PATH = Path(__file__).with_name("event_json.lark")
MAX_DEPTH = 64


# --- the tree ---------------------------------------------------------------------


@dataclass(frozen=True)
class JString:
    value: str
    span: Span


@dataclass(frozen=True)
class JNumber:
    text: str  # the literal, kept verbatim: Decimal(text) is exact, float(text) is not
    span: Span


@dataclass(frozen=True)
class JBool:
    value: bool
    span: Span


@dataclass(frozen=True)
class JNull:
    span: Span


@dataclass(frozen=True)
class JArray:
    items: tuple[JValue, ...]
    span: Span


@dataclass(frozen=True)
class JObject:
    entries: tuple[tuple[JString, JValue], ...]
    span: Span

    def get(self, key: str) -> JValue | None:
        for k, v in self.entries:
            if k.value == key:
                return v
        return None

    def key_span(self, key: str) -> Span:
        for k, _ in self.entries:
            if k.value == key:
                return k.span
        return self.span

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(k.value for k, _ in self.entries)


JValue = JString | JNumber | JBool | JNull | JArray | JObject


# --- repair -----------------------------------------------------------------------


@dataclass(frozen=True)
class Repaired:
    text: str  # same length as the input; only strict JSON remains
    repairs: tuple[Diagnostic, ...]


_PY_LITERALS = {"True": "true", "False": "false", "None": "null"}
_FENCE = re.compile(r"^[ \t]*```[A-Za-z0-9_+-]*[ \t]*$", re.MULTILINE)


def _blank(text: str, start: int, end: int) -> str:
    """Replace a slice with spaces, keeping newlines so line numbers do not move."""
    kept = "".join("\n" if c == "\n" else " " for c in text[start:end])
    return text[:start] + kept + text[end:]


def _offset_span(text: str, offset: int, length: int, filename: str) -> Span:
    line = text.count("\n", 0, offset) + 1
    column = offset - (text.rfind("\n", 0, offset) + 1) + 1
    return Span(filename, line, column, line, column + length)


def repair(text: str, filename: str = "<llm>") -> Repaired:
    """Rewrite model output into strict JSON without moving any character."""
    repairs: list[Diagnostic] = []
    out = text

    fences = list(_FENCE.finditer(text))
    if len(fences) >= 2:
        # A fenced block is an explicit delimiter, so everything outside the first one is
        # commentary and is blanked. Without fences we do not go hunting for a brace inside
        # prose: guessing where the model meant the JSON to start is how a monitor ends up
        # reading half an event.
        open_, close = fences[0], fences[1]
        repairs.append(Diagnostic(
            W_JSON_FENCE, "code fence and surrounding prose removed; emit bare JSON",
            _offset_span(text, open_.start(), len(open_.group()), filename)))
        out = _blank(out, close.start(), len(text))
        out = _blank(out, 0, open_.end())

    # One left-to-right scan, string-aware: a `//` or a `,` inside a string literal is data.
    i, n, in_string = 0, len(out), False
    while i < n:
        c = out[i]
        if in_string:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_string = False
            i += 1
            continue
        if c == '"':
            in_string = True
            i += 1
            continue
        if c == "/" and i + 1 < n and out[i + 1] in "/*":
            end = (out.find("\n", i) if out[i + 1] == "/" else out.find("*/", i) + 2)
            if end <= 0:
                end = n
            repairs.append(Diagnostic(
                W_JSON_COMMENT, "comment removed; JSON has no comments",
                _offset_span(text, i, min(end, n) - i, filename)))
            out = _blank(out, i, min(end, n))
            i = min(end, n)
            continue
        if c == ",":
            j = i + 1
            while j < n and out[j] in " \t\r\n":
                j += 1
            if j < n and out[j] in "}]":
                repairs.append(Diagnostic(
                    W_JSON_TRAILING_COMMA, "trailing comma removed",
                    _offset_span(text, i, 1, filename)))
                out = _blank(out, i, i + 1)
            i += 1
            continue
        if c in "TFN":
            for word, replacement in _PY_LITERALS.items():
                if out.startswith(word, i) and not _is_word_char(out, i + len(word)):
                    repairs.append(Diagnostic(
                        W_JSON_PY_LITERAL,
                        f"{word!r} is Python, not JSON; read as {replacement!r}",
                        _offset_span(text, i, len(word), filename)))
                    out = out[:i] + replacement + out[i + len(word):]
                    break
        i += 1

    return Repaired(out, tuple(repairs))


def _is_word_char(text: str, index: int) -> bool:
    return index < len(text) and (text[index].isalnum() or text[index] == "_")


# --- parse ------------------------------------------------------------------------


class _Cache:
    lalr: Lark | None = None
    earley: Lark | None = None


def lark_parser(parser: str = "lalr") -> Lark:
    """The shared Lark instance. Earley is used only by the cross-check tests."""
    grammar = _GRAMMAR_PATH.read_text()
    if parser == "lalr":
        if _Cache.lalr is None:
            _Cache.lalr = Lark(grammar, start="start", parser="lalr",
                               propagate_positions=True)
        return _Cache.lalr
    if _Cache.earley is None:
        _Cache.earley = Lark(grammar, start="start", parser="earley",
                             ambiguity="explicit", propagate_positions=True)
    return _Cache.earley


_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b",
            "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


def unescape(literal: str) -> str:
    """Decode a JSON string literal, surrogate pairs included."""
    body, out, i = literal[1:-1], [], 0
    while i < len(body):
        c = body[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        kind = body[i + 1]
        if kind == "u":
            code = int(body[i + 2:i + 6], 16)
            i += 6
            if 0xD800 <= code <= 0xDBFF and body[i:i + 2] == "\\u":
                low = int(body[i + 2:i + 6], 16)
                if 0xDC00 <= low <= 0xDFFF:
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    i += 6
            out.append(chr(code))
            continue
        out.append(_ESCAPES[kind])
        i += 2
    return "".join(out)


def parse(text: str, *, filename: str = "<llm>",
          allow_repairs: bool = True) -> tuple[JValue, tuple[Diagnostic, ...]]:
    """Model output -> `(tree, repairs)`. Raises `DiagnosticError` on anything unparseable."""
    prepared = repair(text, filename) if allow_repairs else Repaired(text, ())
    try:
        tree = lark_parser().parse(prepared.text)
    except UnexpectedInput as exc:
        line, column = getattr(exc, "line", 0) or 0, getattr(exc, "column", 0) or 0
        raise DiagnosticError((Diagnostic(
            E_JSON_SYNTAX, _syntax_message(exc),
            Span(filename, line, column, line, column + 1),
            ("the event envelope is a JSON object: "
             '{"id": ..., "action": ..., "payload": {...}, "locals": {...}}',)),)) from exc
    return _Builder(filename).value(tree, 0), prepared.repairs


def _syntax_message(exc: UnexpectedInput) -> str:
    token = getattr(exc, "token", None)
    if token is not None:
        return f"unexpected {str(token)!r} in JSON"
    char = getattr(exc, "char", None)
    return f"unexpected character {char!r} in JSON" if char else "malformed JSON"


class _Builder:
    """Recursive descent over the lark tree, so span and depth handling stay visible."""

    def __init__(self, filename: str) -> None:
        self.filename = filename

    def sp(self, node) -> Span:
        if isinstance(node, Token):
            return Span(self.filename, node.line or 0, node.column or 0,
                        node.end_line or 0, node.end_column or 0)
        meta = getattr(node, "meta", None)
        if meta is None or getattr(meta, "empty", True):
            return Span.unknown(self.filename)
        return Span(self.filename, meta.line, meta.column, meta.end_line, meta.end_column)

    def value(self, node, depth: int) -> JValue:
        if depth > MAX_DEPTH:
            raise DiagnosticError((Diagnostic(
                E_JSON_DEPTH, f"JSON nested deeper than {MAX_DEPTH} levels",
                self.sp(node)),))
        if isinstance(node, Token):
            span = self.sp(node)
            if node.type == "STRING":
                return JString(unescape(str(node)), span)
            if node.type == "NUMBER":
                return JNumber(str(node), span)
            if node.type in ("TRUE", "FALSE"):
                return JBool(node.type == "TRUE", span)
            return JNull(span)
        return getattr(self, node.data)(node, depth)

    def empty_object(self, t: Tree, depth: int) -> JObject:
        return JObject((), self.sp(t))

    def empty_array(self, t: Tree, depth: int) -> JArray:
        return JArray((), self.sp(t))

    def array(self, t: Tree, depth: int) -> JArray:
        return JArray(tuple(self.value(c, depth + 1) for c in t.children), self.sp(t))

    def object(self, t: Tree, depth: int) -> JObject:
        entries, seen, problems = [], {}, []
        for pair in t.children:
            key_token, value_node = pair.children
            key = JString(unescape(str(key_token)), self.sp(key_token))
            if key.value in seen:
                problems.append(Diagnostic(
                    E_DUPLICATE_KEY, f"duplicate key {key.value!r}", key.span,
                    (f"first written at {seen[key.value]}",
                     "JSON permits this and readers disagree about which wins, "
                     "so steergen rejects it")))
            seen[key.value] = key.span
            entries.append((key, self.value(value_node, depth + 1)))
        if problems:
            raise DiagnosticError(tuple(problems))
        return JObject(tuple(entries), self.sp(t))
