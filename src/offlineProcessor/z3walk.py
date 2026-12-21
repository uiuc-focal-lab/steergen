"""Which uninterpreted constants a Z3 formula mentions, without walking it twice.

Quantifier elimination (`reduce`, `string_qe`) asks this of the same subformulas over and
over: `_scope`, then `_components` per conjunct, then `_group`, then `_scope` one level
down, and string elimination at every level of its DNF. Walked node by node through the
Python bindings, each question costs several foreign calls per node, and together they were
most of the offline build. Two things fix that, without changing any answer:

* **One walk per node.** A node's constant set is the union of its children's, computed bottom
  up once and remembered (`NameIndex`). `shared()` keeps one index for a whole elimination.
* **The C API directly.** The walk calls the raw ctypes entry points behind `z3core`'s
  wrappers (`_RawZ3`), skipping their per-call error check: these accessors cannot fail on a
  well-formed node of a live context.

`constant_nodes` keeps the exact order of the walk it replaces, because that order is the
order of the variables handed to Z3's tactics, and so part of what a table prints as.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import z3
from z3 import z3core

_EMPTY: frozenset[str] = frozenset()


class _RawZ3:
    """The raw ctypes entry points behind `z3core`'s wrappers, without their error check.

    `z3core` keeps no handle on the library; each wrapper holds its foreign function as a
    default argument (`Elementaries.f`), with the argument and result types already set."""

    def __getattr__(self, name: str):
        function = getattr(z3core, name).__defaults__[0].f
        setattr(self, name, function)
        return function


_lib = _RawZ3()


def _name(ctx, decl) -> str:
    """`decl.name()`, as the bindings spell it (`k!n` for a numbered symbol)."""
    symbol = _lib.Z3_get_decl_name(ctx, decl)
    if _lib.Z3_get_symbol_kind(ctx, symbol) == z3.Z3_INT_SYMBOL:
        return f"k!{_lib.Z3_get_symbol_int(ctx, symbol)}"
    return z3core.Z3_get_symbol_string(ctx, symbol)


def _uninterpreted_constant(ctx, node) -> str | None:
    """The name of `node` if it is an uninterpreted constant (what `z3.is_const` and
    `decl().kind() == Z3_OP_UNINTERPRETED` both hold of), else None."""
    if _lib.Z3_get_ast_kind(ctx, node) != z3.Z3_APP_AST:
        return None
    app = _lib.Z3_to_app(ctx, node)
    if _lib.Z3_get_app_num_args(ctx, app):
        return None
    decl = _lib.Z3_get_app_decl(ctx, app)
    if _lib.Z3_get_decl_kind(ctx, decl) != z3.Z3_OP_UNINTERPRETED:
        return None
    return _name(ctx, decl)


def _children(ctx, node) -> list:
    """`ExprRef.children()` on a raw node: an application's arguments, a quantifier's body."""
    kind = _lib.Z3_get_ast_kind(ctx, node)
    if kind == z3.Z3_APP_AST:
        app = _lib.Z3_to_app(ctx, node)
        return [_lib.Z3_get_app_arg(ctx, app, i)
                for i in range(_lib.Z3_get_app_num_args(ctx, app))]
    if kind == z3.Z3_QUANTIFIER_AST:
        return [_lib.Z3_get_quantifier_body(ctx, node)]
    return []                                   # numerals, bound variables


class NameIndex:
    """`constants` for every node seen, each node walked once.

    Z3 reuses the id of a node once nothing references it, so an id is only a key while its
    node is alive: every root asked about is kept in `_roots` for the life of the index, and
    with it every node below it.
    """

    def __init__(self) -> None:
        self._names: dict[int, frozenset[str]] = {}
        self._roots: list = []

    def of(self, expr) -> frozenset[str]:
        names = self._names
        ctx = expr.ctx.ref()
        root = expr.as_ast()
        key = _lib.Z3_get_ast_id(ctx, root)
        if key in names:
            return names[key]
        self._roots.append(expr)
        pending: dict[int, list] = {}
        stack = [root]
        while stack:
            node = stack[-1]
            nid = _lib.Z3_get_ast_id(ctx, node)
            if nid in names:
                stack.pop()
                continue
            children = pending.get(nid)
            if children is None:
                children = _children(ctx, node)
                if not children:
                    name = _uninterpreted_constant(ctx, node)
                    names[nid] = _EMPTY if name is None else frozenset((name,))
                    stack.pop()
                    continue
                pending[nid] = children
                todo = [c for c in children if _lib.Z3_get_ast_id(ctx, c) not in names]
                if todo:
                    stack.extend(todo)
                    continue
            stack.pop()
            del pending[nid]
            sets = [s for s in (names[_lib.Z3_get_ast_id(ctx, c)] for c in children) if s]
            names[nid] = (_EMPTY if not sets else sets[0] if len(sets) == 1
                          else frozenset().union(*sets))
        return names[key]


#: The index of the `shared()` block in progress (single-threaded).
_ACTIVE: NameIndex | None = None


@contextmanager
def shared() -> Iterator[NameIndex]:
    """One index for every `constants` call inside the block; an inner block reuses the
    outer one. Formulas built inside stay alive until the outermost block ends."""
    global _ACTIVE
    if _ACTIVE is not None:
        yield _ACTIVE
        return
    _ACTIVE = NameIndex()
    try:
        yield _ACTIVE
    finally:
        _ACTIVE = None


def constants(expr) -> frozenset[str]:
    """The names of the uninterpreted constants in `expr` (bound variables excluded)."""
    return (_ACTIVE if _ACTIVE is not None else NameIndex()).of(expr)


def constant_nodes(expr) -> list:
    """The uninterpreted constants of `expr` as expressions, in the order of a depth-first
    walk that pops the last pushed node and pushes children left to right, each node once —
    the order of the bindings-level walk this replaces, kept exactly."""
    ctx_obj = expr.ctx
    ctx = ctx_obj.ref()
    found: dict[str, object] = {}
    seen: set[int] = set()
    stack = [expr.as_ast()]
    while stack:
        node = stack.pop()
        nid = _lib.Z3_get_ast_id(ctx, node)
        if nid in seen:
            continue
        seen.add(nid)
        name = _uninterpreted_constant(ctx, node)
        if name is not None:
            found[name] = node
        stack.extend(_children(ctx, node))
    return [z3.z3._to_expr_ref(node, ctx_obj) for node in found.values()]


# --- the few term operations the layered construction does hundreds of thousands of times ---
#
# Each is exactly what the bindings' own function computes, minus their per-call coercion
# and type dispatch, which dominated the explanation tables' build. Anything outside the
# narrow case each one is written for goes to the bindings unchanged.

_CONSTANTS: dict[int, tuple[object, int, int]] = {}


def _truth_ids(expr) -> tuple[int, int]:
    """The ids of `true` and `false` in `expr`'s context (kept alive with the context)."""
    ctx = expr.ctx
    hit = _CONSTANTS.get(id(ctx))
    if hit is None or hit[0] is not ctx:
        true, false = z3.BoolVal(True, ctx), z3.BoolVal(False, ctx)
        hit = (ctx, true.get_id(), false.get_id(), true, false)
        _CONSTANTS[id(ctx)] = hit
    return hit[1], hit[2]


_MAIN: list = []


def _main():
    """(main context, its C reference, the id of its `false`, the `false` term)."""
    if not _MAIN:
        ctx = z3.main_ctx()
        false = z3.BoolVal(False, ctx)
        _MAIN.append((ctx, ctx.ref(), false.get_id(), false))
    return _MAIN[0]


def is_false(expr) -> bool:
    """`z3.is_false(expr)`: Z3 hash-conses terms, so the only term that is the constant
    `false` is the one node of that context with `false`'s id."""
    ctx, ref, false_id, _ = _main()
    if expr.ctx is ctx:
        return _lib.Z3_get_ast_id(ref, expr.ast) == false_id
    return expr.get_id() == _truth_ids(expr)[1]


def is_true(expr) -> bool:
    """`z3.is_true(expr)`, by id, as `is_false`."""
    return expr.get_id() == _truth_ids(expr)[0]


def same(a, b) -> bool:
    """`a.eq(b)`: structurally equal terms of one context are one node, with one id."""
    return a.ctx is b.ctx and a.get_id() == b.get_id()


def _boolean_args(args) -> bool:
    if not args:
        return False
    ctx = args[0].ctx
    return all(isinstance(a, z3.BoolRef) and a.ctx is ctx for a in args)


def mk_and(*args):
    """`z3.And(*args)` for Boolean terms of one context: the same `Z3_mk_and` term."""
    if not _boolean_args(args):
        return z3.And(*args)
    ctx = args[0].ctx
    array = (z3.Ast * len(args))(*(a.as_ast() for a in args))
    return z3.BoolRef(z3core.Z3_mk_and(ctx.ref(), len(args), array), ctx)


def mk_or(*args):
    """`z3.Or(*args)` for Boolean terms of one context: the same `Z3_mk_or` term."""
    if not _boolean_args(args):
        return z3.Or(*args)
    ctx = args[0].ctx
    array = (z3.Ast * len(args))(*(a.as_ast() for a in args))
    return z3.BoolRef(z3core.Z3_mk_or(ctx.ref(), len(args), array), ctx)
