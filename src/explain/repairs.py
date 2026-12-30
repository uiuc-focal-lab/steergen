"""Repairs for a refusal at S3 (a read of an unbound register, a call's own condition), made
exact for the slice the event was refused in.

`concrete_step` is the definition of the semantics and stays plain: an unbound read lists
every event that binds the register, and a false `well_formed` asks to make it true. Here,
in the explainer, the same refusal is told with what the slice already fixes:

- a binder whose `well_formed` reads only the slice id and is false for it can never happen
  in this slice, so it is not offered;
- a false conjunct that reads only the slice id cannot be made true by any value: the event
  is not allowed in this slice, whatever its values;
- a false conjunct that also reads the event's own values is also told as what it comes to
  with what the slice holds put in (`_residual`): a condition on the event's own values
  only, beneath the repair `concrete_step` states;
- the values a false conjunct was read with are split into the event's own (its locals and
  what it binds) and what the slice holds (its id, the registers it reads), which no value
  of the call can change;
- a tuple id's components are shown by their declared names (`inventory_reported`), not as
  `id.4`.

The decision, its stage and its codes are never changed.
"""

from __future__ import annotations

from dataclasses import replace

from ..core import theory_ast as T
from ..core.diagnostics import Diagnostic
from ..core.evaluate import EvaluationError, eval_formula
from ..core.events import RawEvent, show_value
from ..core.policy import PLAIN_SLICE_KEY, slice_value
from ..core.ports import BIND, EXTEND
from ..core.theory_pretty import render
from ..onlineProcessor.concrete_step import (E_NOT_WELL_FORMED, E_UNBOUND_USE, conjuncts,
                                             environment)
from ..onlineProcessor.result import Decision, Rejection
from ..offlineProcessor.theory_z3 import SatStatus, is_satisfiable
from ..onlineProcessor.slice_state import ListFull, SliceState, WriteOnceViolation


def refine(policy, state: SliceState, event: RawEvent, result, *, detail: bool = False):
    """`result` with its repairs (and, for a false condition, its diagnostics) told for this
    slice; anything else unchanged. `detail` (`Explainer.detail`) adds the residual repair
    and splits the note's values."""
    if not isinstance(result, Rejection):
        return result
    schema = policy.event_table.get(event.action)
    if schema is None:
        return result
    if E_UNBOUND_USE in result.codes:
        return _unbound(policy, state, event, result, schema)
    if result.decision == Decision.REJECT_LOCAL and E_NOT_WELL_FORMED in result.codes:
        return _local(policy, state, event, result, schema, detail)
    return result


def possible(schema, slice_id) -> bool:
    """False only when the event's well_formed reads nothing but the slice id and is false
    for this one: no values it is given can make it hold here."""
    formula = schema.well_formed
    free = T.free_vars(formula)
    if any(var.kind != T.SLICE for var in free):
        return True
    try:
        return bool(eval_formula(formula, {v: slice_value(slice_id, v.name) for v in free}))
    except EvaluationError:
        return True


def _unsatisfiable(formula) -> bool:
    """True only when the solver proves `formula` unsatisfiable. A formula it cannot translate
    (list membership) or decide is not. Any solver question asked while telling a refusal goes
    through here: a raise inside an explanation ended an episode (sneaky-sasquatch case_021)."""
    try:
        return is_satisfiable(formula, timeout_ms=2000).status == SatStatus.UNSAT
    except Exception:                         # an explanation never changes a decision
        return False


def _residual(node, env: dict):
    """`node` with the variables of `env` fixed to their values: True, False, or what is
    left of it, a formula over the other variables."""
    free = T.free_vars(node)
    if free <= env.keys():
        try:
            return bool(eval_formula(node, {v: env[v] for v in free}))
        except EvaluationError:
            return node
    if isinstance(node, T.Not):
        inner = _residual(node.operand, env)
        return (not inner) if isinstance(inner, bool) else T.Not(inner)
    if isinstance(node, (T.And, T.Or)):
        decides = isinstance(node, T.Or)        # the operand value that decides the whole
        rest = []
        for operand in node.operands:
            r = _residual(operand, env)
            if r is decides:
                return decides
            if r is not (not decides):
                rest.append(r)
        if not rest:
            return not decides
        return rest[0] if len(rest) == 1 else type(node)(tuple(rest))
    return T.substitute(node, {v: T.Const(env[v], v.sort) for v in free if v in env})


def _values(env: dict, named: dict, title: str) -> str:
    return (title + ", ".join(f"{named.get(v, v).name}={show_value(x)}"
                              for v, x in sorted(env.items(), key=lambda i: i[0].name))
            if env else "")


def _binders(policy, register: str, slice_id) -> list[str]:
    return [s.name for s in policy.events if possible(s, slice_id)
            and any(p.mode == BIND and p.register == register for p in s.signature.ports)]


def _unbound(policy, state, event, result, schema):
    register = next((p.register for p in schema.signature.ports
                     if p.mode not in (BIND, EXTEND) and p.register not in state.store), None)
    if register is None:
        return result
    binders = _binders(policy, register, event.slice_id)
    repair = (f"an event binding {register} must come first: "
              + ", ".join(f"{b}({register})" for b in binders) if binders
              else f"no event can bind {register} in this slice")
    return replace(result, repairs=(repair,))


def _local(policy, state, event, result, schema, detail=False):
    store = state.store                       # the post-update valuation, as S3b reads it
    try:
        for port in schema.signature.ports:
            if port.mode == BIND:
                store = store.bind(port.register, event.payload[port.register])
            elif port.mode == EXTEND:
                store = store.extend(port.register, event.payload[port.register],
                                     policy.list_table[port.register][1],
                                     policy.is_set(port.register))
    except (KeyError, ListFull, WriteOnceViolation):
        return result
    key = getattr(policy, "slice_key", PLAIN_SLICE_KEY)
    named = {}
    if key.is_tuple:
        for var, (name, _) in zip(key.vars(), key.fields, strict=True):
            if name:
                named[var] = T.Var(name, var.sort, var.kind)
    diagnostics, repairs = [], []
    for clause in conjuncts(schema.well_formed):
        env = environment(clause, event, store)
        try:
            holds = bool(eval_formula(clause, env))
        except EvaluationError:
            holds = False
        if holds:
            continue
        text = render(T.substitute(clause, named) if named else clause)
        held = {v: x for v, x in env.items()   # held before this event: no value of it changes
                if v.kind == T.SLICE
                or (v.kind in (T.REGISTER, T.LIST) and v.name in state.store)}
        if detail:
            values = "; ".join(part for part in (
                _values({v: x for v, x in env.items() if v not in held}, named,
                        "this call's values: "),
                _values(held, named, "held by this sequence, not set by this call: "))
                if part)
        else:
            values = _values(env, named, "")
        old = next((d for d in result.diagnostics if d.code == E_NOT_WELL_FORMED), None)
        diagnostics.append(Diagnostic(E_NOT_WELL_FORMED,
                                      f"{event.action} requires `{text}`, which is false here",
                                      old.span if old else event.span,
                                      (f"with {values}",) if values else ()))
        fixed = all(v.kind == T.SLICE for v in T.free_vars(clause))
        left = None if fixed or not detail else _residual(clause, held)
        if fixed:
            repairs.append(f"this call ({event.action}) is not allowed in this slice, whatever "
                           f"its values: `{text}` reads only the slice id; take another step "
                           "instead")
        else:
            repairs.append(f"make `{text}` true")
            if left is False:
                repairs.append(f"with what this sequence already holds, no value of this call "
                               f"({event.action}) makes `{text}` true: take another step "
                               "instead")
            elif left is not None and not isinstance(left, bool) and left != clause:
                repairs.append(f"with what this sequence already holds, that comes to: make "
                               f"`{render(left)}` true")
    if not diagnostics:
        return result
    return replace(result, diagnostics=tuple(diagnostics), repairs=tuple(repairs))
