"""Policy source -> project-owned AST.

The parser does no semantic work: it records what was written, with spans, and rejects only
what the grammar cannot describe. Every unknown name, sort error and signature mismatch is
the type checker's business.
"""

from __future__ import annotations

from pathlib import Path

from lark import Lark, Token, Tree
from lark.exceptions import UnexpectedCharacters, UnexpectedInput, UnexpectedToken

from ..core.diagnostics import (
    E_PARSE,
    E_SLICE_ID,
    E_USE_DOUBLE_EQUALS,
    Diagnostic,
    DiagnosticError,
    Span,
)
from . import ast as A

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")
_UNARY_ALIAS = {
    "f_not": "not", "f_next": "X", "f_prev": "Y",
    "f_ev": "F", "f_glob": "G", "f_once": "O",
}
_BINARY_ALIAS = {
    "f_implies": "implies", "f_or": "or", "f_and": "and",
    "f_until": "U", "f_since": "S",
}


class _Cache:
    lalr: Lark | None = None
    earley: Lark | None = None


def _grammar() -> str:
    return _GRAMMAR_PATH.read_text()


def lark_parser(parser: str = "lalr") -> Lark:
    """The shared Lark instance. Earley is used only by the cross-check tests."""
    if parser == "lalr":
        if _Cache.lalr is None:
            _Cache.lalr = Lark(_grammar(), start="policy", parser="lalr",
                               propagate_positions=True)
        return _Cache.lalr
    if _Cache.earley is None:
        _Cache.earley = Lark(_grammar(), start="policy", parser="earley",
                             ambiguity="explicit", propagate_positions=True)
    return _Cache.earley


# --- span plumbing ---------------------------------------------------------------


def _span(node, filename: str) -> Span:
    if isinstance(node, Token):
        return Span(filename, node.line or 0, node.column or 0,
                    node.end_line or 0, node.end_column or 0)
    meta = getattr(node, "meta", None)
    if meta is None or getattr(meta, "empty", True):
        return Span.unknown(filename)
    return Span(filename, meta.line, meta.column, meta.end_line, meta.end_column)


class _Builder:
    """Recursive-descent over the lark tree. Explicit, so span handling stays visible."""

    def __init__(self, filename: str) -> None:
        self.filename = filename

    def sp(self, node) -> Span:
        return _span(node, self.filename)

    # -- policy ---------------------------------------------------------------
    def policy(self, t: Tree) -> A.Policy:
        name = str(t.children[0])
        decls = [self.declaration(c) for c in t.children[1:-1]]
        formula = self.formula(t.children[-1])
        return A.Policy(name, tuple(decls), formula, self.sp(t))

    def declaration(self, t: Tree):
        return getattr(self, t.data)(t)

    def sort_decl(self, t: Tree) -> A.SortDecl:
        name = str(t.children[0])
        body = t.children[1]
        if isinstance(body, Tree) and body.data == "enum_body":
            members = tuple(str(c) for c in body.children)
            return A.SortDecl(name, members, None, self.sp(t))
        return A.SortDecl(name, (), self.sort_name(body), self.sp(t))

    def sort_name(self, t) -> str:
        return str(t.children[0]) if isinstance(t, Tree) else str(t)

    def id_decl(self, t: Tree) -> A.IdDecl:
        body = t.children[0]
        if isinstance(body, Tree) and body.data == "id_tuple":
            fields = tuple(A.IdField(None if f.children[0] is None else str(f.children[0]),
                                     self.sort_name(f.children[1]), self.sp(f))
                           for f in body.children)
            return A.IdDecl(fields, True, self.sp(t))
        return A.IdDecl((A.IdField(None, self.sort_name(body), self.sp(t)),), False, self.sp(t))

    def register_decl(self, t: Tree) -> A.RegisterDecl:
        return A.RegisterDecl(str(t.children[0]), self.sort_name(t.children[1]), self.sp(t))

    def list_decl(self, t: Tree) -> A.ListDecl:
        kind, name, sort, capacity = t.children
        return A.ListDecl(str(name), self.sort_name(sort), int(capacity), self.sp(t),
                          str(kind) == "set")

    def event_decl(self, t: Tree) -> A.EventDecl:
        name, ports, locals_, wf = t.children
        return A.EventDecl(str(name), self.ports(ports), self.local_decls(locals_),
                           self.expr(wf), self.sp(t))

    def event_label_decl(self, t: Tree) -> A.EventLabelDecl:
        name, ports, matches, when = t.children
        return A.EventLabelDecl(str(name), self.ports(ports), str(matches),
                                self.expr(when), self.sp(t))

    def goal_decl(self, t: Tree) -> A.GoalDecl:
        name, params, formula = t.children
        return A.GoalDecl(str(name), self.local_decls(params),
                          self.formula(formula), self.sp(t))

    def response_decl(self, t: Tree) -> A.ResponseDecl:
        call, *results = (str(c) for c in t.children)
        return A.ResponseDecl(call, tuple(results), self.sp(t))

    def ports(self, node) -> tuple[A.Port, ...]:
        if node is None:
            return ()
        out = []
        for child in node.children:
            mode = {"bind_port": A.BIND, "use_port": A.USE,
                    "extend_port": A.EXTEND}[child.data]
            out.append(A.Port(mode, str(child.children[1]), self.sp(child)))
        return tuple(out)

    def local_decls(self, node) -> tuple[A.LocalDecl, ...]:
        if node is None:
            return ()
        out = []
        for child in node.children:
            # local_decl children: [optional "local" token dropped by lark] NAME, sort
            name, sort = child.children[-2], child.children[-1]
            out.append(A.LocalDecl(str(name), self.sort_name(sort), self.sp(child)))
        return tuple(out)

    # -- temporal formulas -----------------------------------------------------
    def formula(self, t) -> A.TFormula:
        if isinstance(t, Tree) and t.data in _UNARY_ALIAS:
            return A.TUnary(_UNARY_ALIAS[t.data], self.formula(t.children[0]), self.sp(t))
        if isinstance(t, Tree) and t.data in _BINARY_ALIAS:
            return A.TBinary(_BINARY_ALIAS[t.data], self.formula(t.children[0]),
                             self.formula(t.children[1]), self.sp(t))
        if isinstance(t, Tree) and t.data == "prop_atom":
            return A.TProp(str(t.children[0]), self.ports(t.children[1]), self.sp(t))
        if isinstance(t, Tree) and t.data == "f_true":
            return A.TTrue(self.sp(t))
        if isinstance(t, Tree) and t.data == "f_false":
            return A.TFalse(self.sp(t))
        if isinstance(t, Tree) and t.data == "f_end":
            return A.TEnd(self.sp(t))
        raise AssertionError(f"unhandled formula node {t!r}")

    # -- theory expressions ----------------------------------------------------
    def expr(self, t) -> A.SExpr:
        if isinstance(t, Token):
            raise AssertionError(f"bare token in expression position: {t!r}")
        data = t.data
        if data == "t_or_":
            return A.SOr(self.expr(t.children[0]), self.expr(t.children[1]), self.sp(t))
        if data == "t_and_":
            return A.SAnd(self.expr(t.children[0]), self.expr(t.children[1]), self.sp(t))
        if data == "t_neg":
            return A.SNot(self.expr(t.children[0]), self.sp(t))
        if data == "compare":
            return A.SCompare(str(t.children[1]), self.expr(t.children[0]),
                              self.expr(t.children[2]), self.sp(t))
        if data in ("member", "not_member"):
            return A.SMember(self.expr(t.children[0]), self.collection(t.children[1]),
                             data == "not_member", self.sp(t))
        if data in ("t_sum_", "t_prod_"):
            return A.SArith(str(t.children[1]), self.expr(t.children[0]),
                            self.expr(t.children[2]), self.sp(t))
        if data == "t_sign":
            return A.SSign(str(t.children[0]), self.expr(t.children[1]), self.sp(t))
        if data == "ref":
            return A.SRef(str(t.children[0]), self.sp(t))
        if data == "index_ref":
            return A.SIndex(str(t.children[0]), int(t.children[1]), self.sp(t))
        if data == "list_fn":
            return A.SListFn(str(t.children[0]), str(t.children[1]), self.sp(t))
        if data == "list_nonempty":
            return A.SListFn("?", str(t.children[0]), self.sp(t))
        if data == "literal":
            return self.literal(t)
        raise AssertionError(f"unhandled expression node {data}")

    def literal(self, t: Tree) -> A.SExpr:
        tok = t.children[0]
        span = self.sp(t)
        if tok.type == "INT":
            return A.SInt(int(tok), span)
        if tok.type == "DECIMAL":
            return A.SDecimal(str(tok), span)
        if tok.type == "STRING":
            return A.SString(_unescape(str(tok)[1:-1]), span)
        raise AssertionError(f"unhandled literal {tok.type}")

    def collection(self, t):
        if isinstance(t, Tree) and t.data == "list_lit":
            return A.SList(tuple(self.expr(c) for c in t.children), self.sp(t))
        if isinstance(t, Tree) and t.data == "list_ref":
            return A.SListRef(str(t.children[0]), self.sp(t))
        if isinstance(t, Tree) and t.data == "regex_lit":
            raw = str(t.children[0])
            return A.SRegex(_unescape(raw[3:-1]), self.sp(t))
        raise AssertionError(f"unhandled collection {t!r}")


_ESCAPE_MAP = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}


def _unescape(raw: str) -> str:
    out, i = [], 0
    while i < len(raw):
        if raw[i] == "\\" and i + 1 < len(raw):
            nxt = raw[i + 1]
            if nxt in _ESCAPE_MAP:
                out.append(_ESCAPE_MAP[nxt])
                i += 2
                continue
            # keep regex escapes such as \d or \. intact for the regex parser
            out.append(raw[i])
            out.append(nxt)
            i += 2
            continue
        out.append(raw[i])
        i += 1
    return "".join(out)


def _diagnose(err: UnexpectedInput, source: str, filename: str) -> Diagnostic:
    line = getattr(err, "line", 0) or 0
    column = getattr(err, "column", 0) or 0
    span = Span(filename, line, column, line, column + 1)
    if isinstance(err, UnexpectedToken):
        tok = err.token
        if str(tok) == "=":
            return Diagnostic(
                E_USE_DOUBLE_EQUALS,
                "'=' is not an equality operator here",
                span,
                ("write '==' for equality; '=' appears only in a sort declaration",),
            )
        if str(tok) == "formula" and "ID" in err.expected:
            return Diagnostic(
                E_SLICE_ID, "the policy does not declare its slice id", span,
                ("every policy declares one, like a register: `id : String`, or a tuple "
                 "`id : (name : Sort, ...)` read as id[0], id[1], ...",))
        if str(tok) == "id" and tok.type == "ID":
            return Diagnostic(E_SLICE_ID, "the slice id is declared more than once", span,
                              ("a policy has exactly one `id : ...` declaration",))
        expected = ", ".join(sorted(err.expected)[:6])
        return Diagnostic(E_PARSE, f"unexpected {str(tok)!r}", span,
                          (f"expected one of: {expected}",) if expected else ())
    if isinstance(err, UnexpectedCharacters):
        char = source[err.pos_in_stream]
        if char == "=":
            # `=` is a terminal only inside a sort declaration, so in an expression the
            # contextual lexer rejects it as a character rather than as a token.
            return Diagnostic(
                E_USE_DOUBLE_EQUALS,
                "'=' is not an equality operator here",
                span,
                ("write '==' for equality; '=' appears only in a sort declaration",),
            )
        return Diagnostic(E_PARSE, f"unexpected character {char!r}", span)
    return Diagnostic(E_PARSE, str(err).splitlines()[0], span)


def parse(source: str, filename: str = "<memory>") -> A.Policy:
    """Parse a whole policy. Raises `DiagnosticError` on any syntax error."""
    try:
        tree = lark_parser("lalr").parse(source)
    except UnexpectedInput as err:
        raise DiagnosticError([_diagnose(err, source, filename)]) from None
    return _Builder(filename).policy(tree)


def parse_expression(source: str, filename: str = "<memory>") -> A.SExpr:
    """Parse a bare theory expression. Used by tests and by goal parameters."""
    grammar = _grammar()
    try:
        tree = Lark(grammar, start="texpr", parser="lalr", propagate_positions=True).parse(source)
    except UnexpectedInput as err:
        raise DiagnosticError([_diagnose(err, source, filename)]) from None
    return _Builder(filename).expr(tree)


def parse_formula(source: str, filename: str = "<memory>") -> A.TFormula:
    """Parse a bare temporal formula."""
    grammar = _grammar()
    try:
        tree = Lark(grammar, start="formula", parser="lalr", propagate_positions=True).parse(source)
    except UnexpectedInput as err:
        raise DiagnosticError([_diagnose(err, source, filename)]) from None
    return _Builder(filename).formula(tree)
