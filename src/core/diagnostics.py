"""Source-located diagnostics.

Every failure in the compiler is a `Diagnostic` with a stable code and a span, never a bare
exception. Codes are part of the public contract: tests assert on them, not on messages.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Span:
    """A half-open source range. Line and column are 1-based, as editors report them."""

    filename: str
    line: int
    column: int
    end_line: int
    end_column: int

    @classmethod
    def unknown(cls, filename: str = "<memory>") -> Span:
        return cls(filename, 0, 0, 0, 0)

    def __str__(self) -> str:
        return f"{self.filename}:{self.line}:{self.column}"


# --- error codes ----------------------------------------------------------------
# Parse
E_PARSE = "E_PARSE"
E_USE_DOUBLE_EQUALS = "E_USE_DOUBLE_EQUALS"
E_NOT_REGULAR = "E_NOT_REGULAR"
E_REGEX_TOO_LARGE = "E_REGEX_TOO_LARGE"
# Declarations
E_DUPLICATE_NAME = "E_DUPLICATE_NAME"
E_UNKNOWN_SORT = "E_UNKNOWN_SORT"
E_SORT_ALIAS_CYCLE = "E_SORT_ALIAS_CYCLE"
E_UNKNOWN_REGISTER = "E_UNKNOWN_REGISTER"
E_UNKNOWN_ACTION = "E_UNKNOWN_ACTION"
E_UNKNOWN_PROPOSITION = "E_UNKNOWN_PROPOSITION"
# Names and sorts inside theory formulas
E_UNKNOWN_NAME = "E_UNKNOWN_NAME"
E_AMBIGUOUS_NAME = "E_AMBIGUOUS_NAME"
E_SORT_MISMATCH = "E_SORT_MISMATCH"
E_NOT_NUMERIC = "E_NOT_NUMERIC"
E_NOT_LINEAR = "E_NOT_LINEAR"
E_DIV_BY_ZERO = "E_DIV_BY_ZERO"
E_EMPTY_LIST = "E_EMPTY_LIST"
E_REG_REG_COMPARE = "E_REG_REG_COMPARE"
E_REGISTER_NOT_IN_PORTS = "E_REGISTER_NOT_IN_PORTS"
E_RESERVED_NAME = "E_RESERVED_NAME"
# The slice id: its declaration, `id[i]`, and an event whose id does not fit it
E_SLICE_ID = "E_SLICE_ID"
# Ports and propositions
E_PORT_SIGNATURE = "E_PORT_SIGNATURE"
E_DUPLICATE_PORT = "E_DUPLICATE_PORT"
# list persistent variables (M14)
E_LIST_CAPACITY = "E_LIST_CAPACITY"
E_PORT_KIND = "E_PORT_KIND"
# F6: a `response` declaration that does not describe a call/result pairing
E_RESPONSE = "E_RESPONSE"
# Temporal. Retired by M12 (every fragment compiles); kept so the code keeps its meaning.
E_UNSUPPORTED_FRAGMENT = "E_UNSUPPORTED_FRAGMENT"
# Event ingestion (LLM-produced JSON -> RawEvent)
E_JSON_SYNTAX = "E_JSON_SYNTAX"
E_JSON_DEPTH = "E_JSON_DEPTH"
E_DUPLICATE_KEY = "E_DUPLICATE_KEY"
E_NOT_AN_OBJECT = "E_NOT_AN_OBJECT"
E_MISSING_FIELD = "E_MISSING_FIELD"
E_UNKNOWN_FIELD = "E_UNKNOWN_FIELD"
E_NULL_VALUE = "E_NULL_VALUE"
E_NUMBER_FORMAT = "E_NUMBER_FORMAT"
E_UNKNOWN_ENUM_MEMBER = "E_UNKNOWN_ENUM_MEMBER"
# Policy warnings (reported, never failures)
W_UNUSED_LABEL = "W_UNUSED_LABEL"
W_EVENT_WITHOUT_LABEL = "W_EVENT_WITHOUT_LABEL"

# Repairs applied to model output before parsing (warnings, not failures)
W_JSON_FENCE = "W_JSON_FENCE"
W_JSON_TRAILING_COMMA = "W_JSON_TRAILING_COMMA"
W_JSON_COMMENT = "W_JSON_COMMENT"
W_JSON_PY_LITERAL = "W_JSON_PY_LITERAL"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    span: Span
    notes: tuple[str, ...] = field(default_factory=tuple)

    def render(self) -> str:
        # A span with no position (an End, a whole-run check) locates nothing: omit it.
        where = f"{self.span}: " if self.span.line else ""
        head = f"{where}{self.code}: {self.message}"
        return "\n".join([head, *(f"  note: {n}" for n in self.notes)])


class DiagnosticError(Exception):
    """Raised with one or more diagnostics. `.codes` is what tests assert on."""

    def __init__(self, diagnostics: tuple[Diagnostic, ...] | list[Diagnostic]):
        self.diagnostics: tuple[Diagnostic, ...] = tuple(diagnostics)
        super().__init__("\n".join(d.render() for d in self.diagnostics))

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(d.code for d in self.diagnostics)


class DiagnosticCollector:
    """Accumulates diagnostics so one pass can report several errors, not just the first."""

    def __init__(self) -> None:
        self._items: list[Diagnostic] = []

    def add(self, code: str, message: str, span: Span, *notes: str) -> None:
        self._items.append(Diagnostic(code, message, span, tuple(notes)))

    def extend(self, others: DiagnosticCollector) -> None:
        self._items.extend(others._items)

    @property
    def items(self) -> tuple[Diagnostic, ...]:
        return tuple(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def raise_if_any(self) -> None:
        if self._items:
            raise DiagnosticError(self._items)
