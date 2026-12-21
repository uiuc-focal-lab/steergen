"""Name resolution and static semantics: `Policy` -> `CheckedPolicy`.

Everything the later stages rely on is established here: sorts, exact port signatures, the
typed theory AST, and the temporal fragment. Diagnostics accumulate, so one run reports
several errors rather than only the first.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ..core import theory_ast as T
from ..core.diagnostics import (
    E_AMBIGUOUS_NAME,
    E_DIV_BY_ZERO,
    E_DUPLICATE_NAME,
    E_DUPLICATE_PORT,
    E_EMPTY_LIST,
    E_LIST_CAPACITY,
    E_NOT_LINEAR,
    E_NOT_NUMERIC,
    E_NOT_REGULAR,
    E_PORT_KIND,
    E_PORT_SIGNATURE,
    E_REG_REG_COMPARE,
    E_REGEX_TOO_LARGE,
    E_REGISTER_NOT_IN_PORTS,
    E_RESPONSE,
    E_RESERVED_NAME,
    E_SLICE_ID,
    E_SORT_ALIAS_CYCLE,
    E_SORT_MISMATCH,
    E_UNKNOWN_ACTION,
    E_UNKNOWN_NAME,
    E_UNKNOWN_PROPOSITION,
    E_UNKNOWN_REGISTER,
    E_UNKNOWN_SORT,
    W_EVENT_WITHOUT_LABEL,
    W_UNUSED_LABEL,
    Diagnostic,
    DiagnosticCollector,
    Span,
)
from ..core.policy import (
    PLAIN_SLICE_KEY,
    SLICE_ID,
    EventLabel,
    EventSchema,
    ListDecl,
    PortSignature,
    SliceKey,
    _Declarations,
    component_name,
)
from ..core.ports import EXTEND
from ..core.regex import RegexSyntaxError, parse_regex
from ..core.regex_dfa import RegexTooLarge, dfa_of
from ..core.sorts import BOOL, INT, PREDECLARED, REAL, STRING, Sort, numeric_join
from . import ast as A
from .fragment import Fragment, classify

_ORDER_OPS = frozenset({"<", "<=", ">", ">="})
_EQ_OPS = frozenset({"==", "!="})


class _Failed(Exception):
    """Local control flow: this subexpression already produced a diagnostic."""


# --- checked output --------------------------------------------------------------


#: The largest capacity a list persistent variable may declare (M14). Each list multiplies
#: the offline table by (capacity + 1); raise this only with measurements.
MAX_LIST_CAPACITY = 4

@dataclass(frozen=True)
class CheckedGoal:
    name: str
    params: tuple[tuple[str, Sort], ...]
    formula: A.TFormula
    span: Span


@dataclass(frozen=True)
class CheckedPolicy(_Declarations):
    name: str
    sorts: tuple[tuple[str, Sort], ...]
    registers: tuple[tuple[str, Sort], ...]
    events: tuple[EventSchema, ...]
    labels: tuple[EventLabel, ...]
    goals: tuple[CheckedGoal, ...]
    formula: A.TFormula
    fragment: Fragment
    #: Reported, never fatal: e.g. `W_UNUSED_LABEL` for a label the formula never reads.
    warnings: tuple[Diagnostic, ...] = ()
    #: List persistent variables (M14): (name, element sort, capacity). Empty for every
    #: policy that declares none, which is what routes it down the pre-M14 path.
    lists: tuple[ListDecl, ...] = ()
    #: The lists declared with `set` (F3): `+L` skips a value they already hold.
    sets: frozenset[str] = frozenset()
    #: The slice id's declared shape (`id : ...`).
    slice_key: SliceKey = PLAIN_SLICE_KEY
    #: F6: (agent event, the environment events that answer it), from `response` lines.
    responses: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def formula_propositions(self) -> frozenset[str]:
        """`AP_Phi`: the labels the formula reads, and the policy automaton's alphabet.

        A label the formula never mentions cannot change whether the formula holds, so the
        policy automaton, its validation and plain extendability are built over this set.
        The other labels stay declared, because an objective may read them (M9c.0).
        """
        return formula_propositions(self.formula)


# --- scope -----------------------------------------------------------------------


@dataclass
class Scope:
    locals: dict[str, Sort]
    ports: dict[str, Sort]  # registers visible through the declaration's port list
    enum_consts: dict[str, Sort]
    all_registers: dict[str, Sort]


# --- the checker -----------------------------------------------------------------


class _Checker:
    def __init__(self, policy: A.Policy) -> None:
        self.policy = policy
        self.diag = DiagnosticCollector()
        self.sorts: dict[str, Sort] = dict(PREDECLARED)
        self.enum_consts: dict[str, Sort] = {}
        self.registers: dict[str, Sort] = {}
        self.lists: dict[str, tuple[Sort, int]] = {}
        self.sets: set[str] = set()
        self.slice_key: SliceKey = PLAIN_SLICE_KEY
        # One namespace per kind: an event and the label that classifies it routinely share
        # a name (`eventLabel Confirmed[...] matches Confirmed when true`), so putting them
        # in one namespace would make the natural spelling a duplicate-declaration error.
        self.declared: dict[str, dict[str, Span]] = {
            kind: {} for kind in ("sort", "register", "event", "label", "goal")
        }

    # -- helpers ---------------------------------------------------------------
    def reserved(self, name: str, span: Span, kind: str) -> bool:
        if name != SLICE_ID:
            return False
        self.diag.add(E_RESERVED_NAME, f"{name!r} is reserved and cannot name a {kind}", span,
                      "`id` always means the id of the event's slice; pick another name")
        return True

    def declare(self, name: str, span: Span, kind: str) -> bool:
        seen = self.declared[kind]
        if name in seen:
            self.diag.add(E_DUPLICATE_NAME, f"{kind} {name!r} is already declared", span,
                          f"first declared at {seen[name]}")
            return False
        seen[name] = span
        return True

    def resolve_sort(self, name: str, span: Span) -> Sort:
        if name in self.sorts:
            return self.sorts[name]
        self.diag.add(E_UNKNOWN_SORT, f"unknown sort {name!r}", span,
                      f"declared sorts: {', '.join(sorted(self.sorts))}")
        return BOOL  # keep checking; the diagnostic is already recorded

    # -- declarations ----------------------------------------------------------
    def collect_sorts(self) -> None:
        decls = self.policy.of_type(A.SortDecl)
        for d in decls:
            if d.name in PREDECLARED:
                self.diag.add(E_DUPLICATE_NAME,
                              f"{d.name!r} is a predeclared sort and cannot be redefined",
                              d.span)
                continue
            self.declare(d.name, d.span, "sort")
        # enums first: an alias may point at one
        for d in decls:
            if d.members:
                sort = Sort(d.name, d.members)
                self.sorts[d.name] = sort
                for member in d.members:
                    self.reserved(member, d.span, "enum constant")
                    if member in self.enum_consts:
                        self.diag.add(E_AMBIGUOUS_NAME,
                                      f"enum constant {member!r} belongs to more than one sort",
                                      d.span)
                    self.enum_consts[member] = sort
        # aliases, resolved transitively with cycle detection
        pending = {d.name: d for d in decls if d.alias_of is not None}
        for name, d in pending.items():
            seen, target = {name}, d.alias_of
            while target in pending:
                if target in seen:
                    self.diag.add(E_SORT_ALIAS_CYCLE,
                                  f"sort alias {name!r} is cyclic", d.span)
                    target = None
                    break
                seen.add(target)
                target = pending[target].alias_of
            if target is None:
                self.sorts[name] = BOOL
                continue
            self.sorts[name] = self.resolve_sort(target, d.span)

    def collect_slice_key(self) -> None:
        """`id : S` or `id : (n0 : S0, ...)`, no component name twice. The grammar admits
        exactly one declaration; an AST built by hand without one reads the plain id."""
        decls = self.policy.of_type(A.IdDecl)
        if not decls:
            return
        d = decls[0]
        names: dict[str, Span] = {}
        fields = []
        for f in d.fields:
            if f.name is not None:
                if f.name in names:
                    self.diag.add(E_SLICE_ID, f"id component {f.name!r} is named twice",
                                  f.span, f"first named at {names[f.name]}")
                names[f.name] = f.span
            fields.append((f.name or "", self.resolve_sort(f.sort_name, f.span)))
        self.slice_key = SliceKey(tuple(fields), d.is_tuple)

    def collect_registers(self) -> None:
        for d in self.policy.of_type(A.RegisterDecl):
            if self.reserved(d.name, d.span, "register"):
                continue
            self.declare(d.name, d.span, "register")
            self.registers[d.name] = self.resolve_sort(d.sort_name, d.span)

    def collect_lists(self) -> None:
        """`list L : S[k]`. A list shares the registers' namespace, and `k` is a literal the
        grammar already requires; here it must also be in range."""
        for d in self.policy.of_type(A.ListDecl):
            if self.reserved(d.name, d.span, "list"):
                continue
            if not self.declare(d.name, d.span, "register"):
                continue
            if not 1 <= d.capacity <= MAX_LIST_CAPACITY:
                self.diag.add(E_LIST_CAPACITY,
                              f"list {d.name!r} has capacity {d.capacity}", d.span,
                              f"a list holds between 1 and {MAX_LIST_CAPACITY} values")
                continue
            self.lists[d.name] = (self.resolve_sort(d.sort_name, d.span), d.capacity)
            if d.is_set:
                self.sets.add(d.name)

    def check_ports(self, ports: tuple[A.Port, ...]) -> dict[str, Sort]:
        """The registers the ports make visible. `+L` makes nothing visible: a list is read
        with `in L` anywhere, without a port."""
        visible: dict[str, Sort] = {}
        extended: set[str] = set()
        for port in ports:
            if port.mode == EXTEND:
                if port.register in self.registers:
                    self.diag.add(E_PORT_KIND,
                                  f"+{port.register}: {port.register!r} is a register",
                                  port.span, "extend needs a list; use ↓ or ↑ on a register")
                elif port.register not in self.lists:
                    self.diag.add(E_UNKNOWN_REGISTER,
                                  f"unknown list {port.register!r}", port.span)
                elif port.register in extended:
                    self.diag.add(E_DUPLICATE_PORT,
                                  f"list {port.register!r} appears twice in one port list",
                                  port.span)
                extended.add(port.register)
                continue
            if port.register in self.lists:
                self.diag.add(E_PORT_KIND,
                              f"{port}: {port.register!r} is a list", port.span,
                              f"a list is written with +{port.register} and read with "
                              f"`in {port.register}`")
                continue
            if port.register not in self.registers:
                self.diag.add(E_UNKNOWN_REGISTER,
                              f"unknown register {port.register!r}", port.span)
                continue
            if port.register in visible:
                self.diag.add(E_DUPLICATE_PORT,
                              f"register {port.register!r} appears twice in one port list",
                              port.span)
                continue
            visible[port.register] = self.registers[port.register]
        return visible

    def check_locals(self, decls: tuple[A.LocalDecl, ...]) -> tuple[tuple[str, Sort], ...]:
        out: list[tuple[str, Sort]] = []
        seen: set[str] = set()
        for d in decls:
            if self.reserved(d.name, d.span, "local"):
                continue
            if d.name in seen:
                self.diag.add(E_DUPLICATE_NAME,
                              f"local {d.name!r} is declared twice", d.span)
                continue
            seen.add(d.name)
            out.append((d.name, self.resolve_sort(d.sort_name, d.span)))
        return tuple(out)

    # -- theory expressions ----------------------------------------------------
    def check_guard(self, expr: A.SExpr, scope: Scope) -> T.Formula:
        try:
            node, sort = self.infer(expr, scope)
        except _Failed:
            return T.TRUE
        if sort != BOOL:
            self.diag.add(E_SORT_MISMATCH,
                          f"expected a Bool condition, found {sort}", _span_of(expr))
            return T.TRUE
        return self.as_formula(node)

    def as_formula(self, node) -> T.Formula:
        return T.BoolVar(node) if isinstance(node, _TERMS) else node

    def as_term(self, node, sort: Sort, span: Span):
        if isinstance(node, _TERMS):
            return node
        if isinstance(node, T.BoolConst):
            return T.Const(node.value, BOOL)
        self.diag.add(E_SORT_MISMATCH,
                      "a Bool condition cannot be used as a value here", span)
        raise _Failed

    def infer(self, e: A.SExpr, scope: Scope):
        """Returns (node, sort); the node is a Term unless the sort is Bool."""
        if isinstance(e, A.SInt):
            return T.Const(e.value, INT), INT
        if isinstance(e, A.SDecimal):
            return T.Const(Decimal(e.value), REAL), REAL
        if isinstance(e, A.SString):
            return T.Const(e.value, STRING), STRING
        if isinstance(e, A.SRef):
            return self.infer_ref(e, scope)
        if isinstance(e, A.SIndex):
            return self.infer_index(e)
        if isinstance(e, A.SListFn):
            return self.infer_list_fn(e)
        if isinstance(e, A.SSign):
            inner, sort = self.infer(e.operand, scope)
            if not sort.is_numeric:
                self.diag.add(E_NOT_NUMERIC, f"unary {e.op!r} needs a number, found {sort}",
                              e.span)
                raise _Failed
            term = self.as_term(inner, sort, e.span)
            return (T.Neg(term, sort) if e.op == "-" else term), sort
        if isinstance(e, A.SArith):
            return self.infer_arith(e, scope)
        if isinstance(e, A.SCompare):
            return self.infer_compare(e, scope), BOOL
        if isinstance(e, A.SMember):
            return self.infer_member(e, scope), BOOL
        if isinstance(e, A.SNot):
            inner, sort = self.infer(e.operand, scope)
            self.require_bool(sort, e.span, "not")
            return T.Not(self.as_formula(inner)), BOOL
        if isinstance(e, (A.SAnd, A.SOr)):
            left, ls = self.infer(e.left, scope)
            right, rs = self.infer(e.right, scope)
            op = "and" if isinstance(e, A.SAnd) else "or"
            self.require_bool(ls, e.span, op)
            self.require_bool(rs, e.span, op)
            build = T.conjoin if op == "and" else T.disjoin
            return build(self.as_formula(left), self.as_formula(right)), BOOL
        raise AssertionError(f"unhandled expression {e!r}")

    def require_bool(self, sort: Sort, span: Span, op: str) -> None:
        if sort != BOOL:
            self.diag.add(E_SORT_MISMATCH, f"{op!r} needs Bool operands, found {sort}", span)
            raise _Failed

    def infer_ref(self, e: A.SRef, scope: Scope):
        name = e.name
        if name in ("true", "false"):
            return T.BoolConst(name == "true"), BOOL
        if name == SLICE_ID:
            # The slice id: known from the first event, so readable everywhere without a
            # port. Declaring anything else called `id` is refused, so this never shadows.
            if self.slice_key.is_tuple:
                self.diag.add(E_SLICE_ID, "the slice id is a tuple; read one component",
                              e.span, f"write id[0] .. id[{len(self.slice_key.fields) - 1}]"
                              f" (id : {self.slice_key.describe()})")
                raise _Failed
            sort = self.slice_key.fields[0][1]
            return T.Var(SLICE_ID, sort, T.SLICE), sort
        candidates = []
        if name in scope.locals:
            candidates.append(("local", scope.locals[name]))
        if name in scope.ports:
            candidates.append(("register", scope.ports[name]))
        if name in scope.enum_consts:
            candidates.append(("enum constant", scope.enum_consts[name]))
        if len(candidates) > 1:
            kinds = ", ".join(k for k, _ in candidates)
            self.diag.add(E_AMBIGUOUS_NAME,
                          f"{name!r} could be a {kinds}", e.span,
                          "rename one of them; steergen never shadows silently")
            raise _Failed
        if not candidates:
            if name in scope.all_registers:
                self.diag.add(E_REGISTER_NOT_IN_PORTS,
                              f"register {name!r} is not in this declaration's port list",
                              e.span,
                              f"add ↓{name} or ↑{name} to the brackets to access it")
            else:
                self.diag.add(E_UNKNOWN_NAME, f"unknown name {name!r}", e.span)
            raise _Failed
        kind, sort = candidates[0]
        if kind == "enum constant":
            return T.Const(name, sort), sort
        var_kind = T.LOCAL if kind == "local" else T.REGISTER
        return T.Var(name, sort, var_kind), sort

    def infer_index(self, e: A.SIndex):
        """`id[i]`: component `i` of a tuple slice id, a parameter like `id` itself."""
        if e.name != SLICE_ID:
            self.diag.add(E_SLICE_ID, f"{e.name}[{e.index}]: only the slice id can be indexed",
                          e.span)
            raise _Failed
        key = self.slice_key
        if not key.is_tuple:
            self.diag.add(E_SLICE_ID, f"id[{e.index}]: the slice id is not a tuple", e.span,
                          "declare it as one, e.g. `id : (String, Int)`, or read it as `id`")
            raise _Failed
        if not 0 <= e.index < len(key.fields):
            self.diag.add(E_SLICE_ID, f"id[{e.index}] is out of range", e.span,
                          f"the slice id has {len(key.fields)} components: "
                          f"id : {key.describe()}")
            raise _Failed
        sort = key.fields[e.index][1]
        return T.Var(component_name(e.index), sort, T.SLICE), sort

    def infer_list_fn(self, e: A.SListFn):
        """F3: `last(L)` / `prev(L)` (the element sort; a slot register, so it counts as a
        register in a comparison), `len(L)` (Int) and `?L` (Bool). Readable without a port,
        like `x in L`. Reads see the post-update list."""
        if e.fn not in _LIST_FNS:
            self.diag.add(E_UNKNOWN_NAME, f"unknown function {e.fn!r}", e.span,
                          "lists have last(L), prev(L), len(L) and ?L")
            raise _Failed
        if e.name not in self.lists:
            known = ", ".join(sorted(self.lists)) or "(none)"
            self.diag.add(E_UNKNOWN_NAME, f"unknown list {e.name!r}", e.span,
                          f"declared lists: {known}")
            raise _Failed
        element, _ = self.lists[e.name]
        lst = T.Var(e.name, element, T.LIST)
        if e.name in self.sets and e.fn in ("last", "prev"):
            self.diag.add(E_UNKNOWN_NAME, f"{e.fn}({e.name}): {e.name!r} is a set", e.span,
                          "a set skips repeats, so it has no order to read; declare it as a "
                          "`list` to read last/prev")
            raise _Failed
        if e.fn == "len":
            return T.ListLen(lst), INT
        if e.fn == "?":
            return T.Cmp(">", T.ListLen(lst), T.Const(0, INT)), BOOL
        return T.ListLast(lst, _LIST_FNS[e.fn], element), element

    def infer_arith(self, e: A.SArith, scope: Scope):
        left, ls = self.infer(e.left, scope)
        right, rs = self.infer(e.right, scope)
        joined = numeric_join(ls, rs)
        if joined is None:
            self.diag.add(E_NOT_NUMERIC,
                          f"{e.op!r} needs numbers, found {ls} and {rs}", e.span)
            raise _Failed
        lt = self.as_term(left, ls, e.span)
        rt = self.as_term(right, rs, e.span)
        if e.op == "*" and not (_is_constant(lt) or _is_constant(rt)):
            self.diag.add(E_NOT_LINEAR,
                          "multiplication needs a literal operand", e.span,
                          "non-linear arithmetic would leave the decidable fragment")
            raise _Failed
        if e.op in ("/", "%"):
            if not _is_constant(rt):
                self.diag.add(E_NOT_LINEAR,
                              f"the right operand of {e.op!r} must be a literal", e.span)
                raise _Failed
            if _constant_value(rt) == 0:
                self.diag.add(E_DIV_BY_ZERO, f"division by zero in {e.op!r}", e.span)
                raise _Failed
        sort = INT if (e.op == "%" and joined == INT) else joined
        return T.Arith(e.op, lt, rt, sort), sort

    def infer_compare(self, e: A.SCompare, scope: Scope) -> T.Formula:
        left, ls = self.infer(e.left, scope)
        right, rs = self.infer(e.right, scope)
        if e.op in _ORDER_OPS:
            if numeric_join(ls, rs) is None:
                self.diag.add(E_NOT_NUMERIC,
                              f"{e.op!r} compares numbers, found {ls} and {rs}", e.span)
                raise _Failed
        elif ls == BOOL and rs == BOOL:
            # Bool equality is a Boolean equivalence, not a term comparison.
            lf, rf = self.as_formula(left), self.as_formula(right)
            same = T.disjoin(T.conjoin(lf, rf), T.conjoin(T.Not(lf), T.Not(rf)))
            return same if e.op == "==" else T.Not(same)
        elif numeric_join(ls, rs) is None and ls != rs:
            self.diag.add(E_SORT_MISMATCH,
                          f"cannot compare {ls} with {rs}", e.span)
            raise _Failed
        lt = self.as_term(left, ls, e.span)
        rt = self.as_term(right, rs, e.span)
        self.reject_register_pair(T.Cmp(e.op, lt, rt), e.span)
        return T.Cmp(e.op, lt, rt)

    def infer_member(self, e: A.SMember, scope: Scope) -> T.Formula:
        term_node, sort = self.infer(e.term, scope)
        if isinstance(e.collection, A.SListRef):
            return self.infer_list_member(e, term_node, sort)
        if isinstance(e.collection, A.SRegex):
            if sort != STRING:
                self.diag.add(E_SORT_MISMATCH,
                              f"regular-expression membership needs a String, found {sort}",
                              e.span)
                raise _Failed
            try:
                regex = parse_regex(e.collection.pattern)
            except RegexSyntaxError as err:
                self.diag.add(E_NOT_REGULAR, str(err), e.collection.span)
                raise _Failed from None
            try:
                dfa_of(regex)            # built once here; matching is then linear-time
            except RegexTooLarge as err:
                self.diag.add(E_REGEX_TOO_LARGE, str(err), e.collection.span)
                raise _Failed from None
            term = self.as_term(term_node, sort, e.span)
            built: T.Formula = T.InRegex(term, regex, e.collection.pattern)
        else:
            if not e.collection.items:
                self.diag.add(E_EMPTY_LIST, "membership list must not be empty", e.span)
                raise _Failed
            if sort == BOOL:
                self.diag.add(E_SORT_MISMATCH,
                              "membership is not defined for Bool", e.span,
                              "write an equivalence instead")
                raise _Failed
            values: list[T.Const] = []
            for item in e.collection.items:
                node, item_sort = self.infer(item, scope)
                if not isinstance(node, T.Const):
                    self.diag.add(E_SORT_MISMATCH,
                                  "membership lists hold constants only", _span_of(item))
                    raise _Failed
                if numeric_join(sort, item_sort) is None and item_sort != sort:
                    self.diag.add(E_SORT_MISMATCH,
                                  f"list element of sort {item_sort} in a list of {sort}",
                                  _span_of(item))
                    raise _Failed
                values.append(node)
            term = self.as_term(term_node, sort, e.span)
            built = T.InSet(term, tuple(values))
        self.reject_register_pair(built, e.span)
        return T.Not(built) if e.negated else built

    def infer_list_member(self, e: A.SMember, term_node, sort: Sort) -> T.Formula:
        """`e in L`: a Boolean, never a rejection, readable without a port (M14)."""
        name = e.collection.name
        if name not in self.lists:
            known = ", ".join(sorted(self.lists)) or "(none)"
            self.diag.add(E_UNKNOWN_NAME, f"unknown list {name!r}", e.collection.span,
                          f"declared lists: {known}")
            raise _Failed
        element, _ = self.lists[name]
        if sort != element and numeric_join(sort, element) is None:
            self.diag.add(E_SORT_MISMATCH,
                          f"{name!r} holds {element}, and this value is {sort}", e.span)
            raise _Failed
        term = self.as_term(term_node, sort, e.span)
        stored = sorted({v.name for v in T.free_vars(term) if v.kind == T.REGISTER}
                        | {_render_read(r) for r in T.list_reads(term)
                           if isinstance(r, T.ListLast)})
        if stored:
            self.diag.add(E_REG_REG_COMPARE,
                          f"`{', '.join(stored)} in {name}` compares a register with a list",
                          e.span, "the value tested must be a local, a payload field or id")
            raise _Failed
        built = T.InList(term, T.Var(name, element, T.LIST))
        return T.Not(built) if e.negated else built

    def reject_register_pair(self, node, span: Span) -> None:
        # `last(L)` / `prev(L)` read a slot register, so they count; `len(L)` does not.
        regs = ({v.name for v in T.free_vars(node) if v.kind == T.REGISTER}
                | {_render_read(r) for r in T.list_reads(node) if isinstance(r, T.ListLast)})
        if len(regs) > 1:
            self.diag.add(E_REG_REG_COMPARE,
                          f"one comparison mentions registers {', '.join(sorted(regs))}",
                          span,
                          "comparing two persistent registers is outside the language")

    # -- temporal formula ------------------------------------------------------
    def check_formula(self, node: A.TFormula,
                      signatures: dict[str, PortSignature]) -> None:
        if isinstance(node, A.TProp):
            declared = signatures.get(node.name)
            if declared is None:
                self.diag.add(E_UNKNOWN_PROPOSITION,
                              f"unknown proposition {node.name!r}", node.span,
                              f"declared: {', '.join(sorted(signatures)) or '(none)'}")
                return
            used = PortSignature(node.ports)
            if used != declared:
                self.diag.add(E_PORT_SIGNATURE,
                              f"proposition {node.name!r} used with {used}, declared {declared}",
                              node.span,
                              "a formula occurrence must repeat the declared signature exactly")
            for port in node.ports:
                if port.register not in self.registers and port.register not in self.lists:
                    self.diag.add(E_UNKNOWN_REGISTER,
                                  f"unknown register {port.register!r}", port.span)
            return
        if isinstance(node, A.TUnary):
            self.check_formula(node.operand, signatures)
        elif isinstance(node, A.TBinary):
            self.check_formula(node.left, signatures)
            self.check_formula(node.right, signatures)

    # -- top level -------------------------------------------------------------
    def run(self) -> CheckedPolicy:
        self.collect_sorts()
        self.collect_slice_key()
        self.collect_registers()
        self.collect_lists()

        events: list[EventSchema] = []
        for d in self.policy.of_type(A.EventDecl):
            self.declare(d.name, d.span, "event")
            visible = self.check_ports(d.ports)
            locals_ = self.check_locals(d.locals)
            scope = Scope(dict(locals_), visible, self.enum_consts, self.registers)
            self.check_name_clashes(locals_, visible, d.span)
            events.append(EventSchema(d.name, PortSignature(d.ports), locals_,
                                      self.check_guard(d.well_formed, scope), d.span))
        event_table = {e.name: e for e in events}

        labels: list[EventLabel] = []
        for d in self.policy.of_type(A.EventLabelDecl):
            self.declare(d.name, d.span, "label")
            visible = self.check_ports(d.ports)
            schema = event_table.get(d.matches)
            if schema is None:
                self.diag.add(E_UNKNOWN_ACTION,
                              f"eventLabel {d.name!r} matches unknown event {d.matches!r}",
                              d.span)
                continue
            extra = PortSignature(d.ports).key - schema.signature.key
            if extra:
                shown = ", ".join(sorted(f"{m}{r}" for m, r in extra))
                self.diag.add(E_PORT_SIGNATURE,
                              f"eventLabel {d.name!r} declares ports its event does not: "
                              f"{shown}", d.span,
                              f"event {schema.name} declares {schema.signature}")
            scope = Scope(schema.local_sorts, visible, self.enum_consts, self.registers)
            labels.append(EventLabel(d.name, PortSignature(d.ports), d.matches,
                                     self.check_guard(d.when, scope), d.span))

        responses = self.check_responses(event_table)

        # Only labels may appear in the formula, so an event with no label is invisible to
        # it: legal (its letter is empty), but usually an oversight, so it is a warning with
        # the fix spelled out.
        labelled = {label.matches for label in labels}
        unlabelled = [
            Diagnostic(W_EVENT_WITHOUT_LABEL, f"event {schema.name!r} has no eventLabel",
                       schema.span,
                       ("only labels may appear in the formula, so this event cannot be "
                        "referred to",
                        f"if that is not intended, add: eventLabel "
                        f"{schema.name}{schema.signature} matches {schema.name} when true"))
            for schema in events if schema.name not in labelled]

        goals: list[CheckedGoal] = []
        signatures = {label.name: label.signature for label in labels}
        for d in self.policy.of_type(A.GoalDecl):
            self.declare(d.name, d.span, "goal")
            params = self.check_locals(d.params)
            self.check_formula(d.formula, signatures)
            goals.append(CheckedGoal(d.name, params, d.formula, d.span))

        self.check_formula(self.policy.formula, signatures)

        fragment = classify(self.policy.formula)   # every fragment compiles since M12

        self.diag.raise_if_any()
        read = formula_propositions(self.policy.formula)
        warnings = tuple(unlabelled) + tuple(
            Diagnostic(W_UNUSED_LABEL,
                       f"label {label.name!r} is not read by the formula", label.span,
                       ("it has no effect on compliance; only an objective can read it",))
            for label in labels if label.name not in read)
        return CheckedPolicy(
            name=self.policy.name,
            sorts=tuple(sorted(self.sorts.items())),
            registers=tuple(self.registers.items()),
            events=tuple(events),
            labels=tuple(labels),
            goals=tuple(goals),
            formula=self.policy.formula,
            fragment=fragment,
            warnings=warnings,
            lists=tuple((name, sort, capacity)
                        for name, (sort, capacity) in self.lists.items()),
            sets=frozenset(self.sets),
            slice_key=self.slice_key,
            responses=responses,
        )

    def check_responses(self, event_table) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """F6: every `response c -> r1 | ... | rn` names declared events; `c` is answered by
        one line only, and no event is both a call that is answered and a result (a result
        is the environment's, a call the agent's). One result may answer several calls
        (operations: `order_placed` answers both ways of placing an order)."""
        out: dict[str, tuple[str, ...]] = {}
        answers: dict[str, str] = {}
        decls = self.policy.of_type(A.ResponseDecl)
        for d in decls:
            ok = True
            for name in (d.call, *d.results):
                if name not in event_table:
                    self.diag.add(E_RESPONSE, f"response: unknown event {name!r}", d.span)
                    ok = False
            if d.call in out:
                self.diag.add(E_RESPONSE, f"event {d.call!r} already has a response", d.span)
                ok = False
            if len(set(d.results)) != len(d.results):
                self.diag.add(E_RESPONSE, f"response of {d.call!r} repeats an event", d.span)
                ok = False
            for r in d.results:
                if r == d.call:
                    self.diag.add(E_RESPONSE, f"event {r!r} cannot answer itself", d.span)
                    ok = False
                answers.setdefault(r, d.call)
            if ok:
                out[d.call] = d.results
        for call in out:
            if call in answers:
                self.diag.add(E_RESPONSE,
                              f"event {call!r} is both answered and a result of "
                              f"{answers[call]!r}",
                              next(d.span for d in decls if d.call == call),
                              "an environment event cannot itself be answered")
        return tuple(sorted(out.items()))

    def check_name_clashes(self, locals_, visible, span: Span) -> None:
        for name, _ in locals_:
            if name in visible:
                self.diag.add(E_AMBIGUOUS_NAME,
                              f"{name!r} is both a local and a register in scope", span,
                              "rename one of them; steergen never shadows silently")


_TERMS = (T.Var, T.Const, T.Arith, T.Neg, T.ListLast, T.ListLen)
#: F3 list reads: name -> how many places before the end (`len` and `?` are handled apart).
_LIST_FNS = {"last": 0, "prev": 1, "len": None, "?": None}


def _render_read(read) -> str:
    return f"{'prev' if read.back == 1 else 'last'}({read.lst.name})"


def _is_constant(term) -> bool:
    return isinstance(term, T.Const) or (isinstance(term, T.Neg) and _is_constant(term.operand))


def _constant_value(term):
    if isinstance(term, T.Const):
        return term.value
    if isinstance(term, T.Neg):
        return -_constant_value(term.operand)
    return None


def _span_of(e) -> Span:
    return getattr(e, "span", Span.unknown())


def formula_propositions(formula: A.TFormula) -> frozenset[str]:
    """The label names a temporal formula mentions."""
    if isinstance(formula, A.TProp):
        return frozenset({formula.name})
    if isinstance(formula, A.TUnary):
        return formula_propositions(formula.operand)
    if isinstance(formula, A.TBinary):
        return formula_propositions(formula.left) | formula_propositions(formula.right)
    return frozenset()


def check(policy: A.Policy) -> CheckedPolicy:
    """Type-check a parsed policy. Raises `DiagnosticError` carrying every error found."""
    return _Checker(policy).run()
