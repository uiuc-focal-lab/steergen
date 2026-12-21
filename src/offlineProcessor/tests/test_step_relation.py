"""M6: the symbolic step relation agrees with the concrete one, and is shaped as §6.3 needs."""

from __future__ import annotations

import pytest
from src.automata.compile import compile_policy
from src.core import theory_ast as T
from src.offlineProcessor.baseline import ExplicitOracle, configurations
from src.offlineProcessor.step_relation import StepRelation
from src.offlineProcessor.symbolic import Z3Steps, check
from src.onlineProcessor.concrete_step import concrete_step
from src.parser.parse import parse as parse_policy
from src.parser.typecheck import check as typecheck
from tests.policy_generator import generate


def setup(source: str):
    policy = typecheck(parse_policy(source))
    dfa = compile_policy(policy).dfa
    return policy, dfa, StepRelation(policy, dfa)


# --- the property M6 exists to satisfy ------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_symbolic_and_concrete_steps_agree(seed):
    """For every configuration and every (q', B'), the relation is satisfiable exactly when
    some concrete event makes that move. Finite sorts, so both sides are exhaustive."""
    policy, dfa, relation = setup(generate(seed))
    steps = Z3Steps(relation)
    oracle = ExplicitOracle(policy, dfa)
    for state in configurations(oracle):
        concrete = set()
        for event in oracle.events(state):
            result = concrete_step(state, event, oracle.ctx)
            if result.accepted:
                concrete.add((result.state.q, result.state.bound))
        symbolic = set()
        for after in (state.bound, *relation.upward(state.bound)):
            for target in relation.targets(state.q):
                expr = steps.instantiate(
                    steps.step(state.bound, after, state.q, target, "t"), state.store.values)
                if check(expr)[0] == "SAT":
                    symbolic.add((target, after))
        assert symbolic == concrete, (seed, str(state))


# --- shape ------------------------------------------------------------------------------

SOURCE = """
policy P {
  id : String
  register amount : Real
  register who : String
  event Open[↓who]() well_formed true
  eventLabel Open[↓who] matches Open when true
  event Pay[↑who, ↓amount](local cap : Real) well_formed amount > 0 and amount <= cap
  eventLabel Pay[↑who, ↓amount] matches Pay when true
  eventLabel Big[↓amount] matches Pay when amount > 1000
  formula G(Big[↓amount] implies F Open[↓who])
}
"""


def test_H_mentions_only_stored_values_and_locals():
    """Frame conditions are structural: H can only talk about x_B."""
    _, dfa, relation = setup(SOURCE)
    for mask in relation.masks:
        for q in dfa.states:
            for target in relation.targets(q):
                names = {v.name for v in T.free_vars(relation.H(mask, q, target))
                         if v.kind != T.LOCAL}
                assert names <= {f"x@{r}" for r in mask}


def test_U_binds_exactly_the_mask_difference():
    _, dfa, relation = setup(SOURCE)
    for mask in relation.masks:
        for after in relation.upward(mask):
            allowed = {f"x@{r}" for r in mask} | {f"y@{r}" for r in after - mask}
            for q in dfa.states:
                for target in relation.targets(q):
                    names = {v.name for v in T.free_vars(relation.U(mask, after, q, target))
                             if v.kind != T.LOCAL}
                    assert names <= allowed


def test_most_mask_pairs_have_no_schema():
    """Bind/use sets are static, so which masks a schema connects is decided syntactically.
    Pay needs `who` bound, so from the empty mask only Open can move upward."""
    _, _, relation = setup(SOURCE)
    assert relation.upward(frozenset()) == (frozenset({"who"}),)
    assert relation.schema_steps(frozenset(), frozenset({"amount"})) == ()


def test_a_label_is_its_condition_not_a_free_boolean():
    """The spec's warning, demonstrated. Encode `Big` as a free Boolean constrained only by
    `Big -> amount > 1000` and a solver may leave it false for a large payment, taking the
    edge reserved for small ones. Substituting the condition makes that unrepresentable."""
    import z3
    from src.automata.symbolic_dfa import guard_props
    from src.offlineProcessor.step_relation import guard_formula

    _, dfa, relation = setup(SOURCE)
    full = frozenset({"who", "amount"})
    (pay,) = [s for s in relation.schema_steps(full, full) if s.schema == "Pay"]
    steps = Z3Steps(relation)
    store = {"who": "w", "amount": T.Decimal(5000)}

    def solve(formula):
        return check(steps.instantiate(formula, store))[0]

    # An edge whose guard mentions Big and that a large payment can never take.
    small_edges = [g for q in dfa.states for g in relation.guards(q).values()
                   if "Big" in guard_props(g)
                   and solve(steps.ctx.formula(pay.enabled(g))) == "UNSAT"]
    assert small_edges
    edge = small_edges[0]

    # The unsound encoding: Big is a free Boolean that merely *implies* its condition.
    free_big = T.BoolVar(T.Var("a@Big", T.BOOL, T.LOCAL))
    meaning = {**dict.fromkeys(pay.declared, T.FALSE), **pay.labels,
               "Big": free_big, "End": T.FALSE}
    unsound = z3.And(steps.ctx.formula(pay.relation),
                     steps.ctx.formula(guard_formula(edge, meaning)),
                     z3.Implies(steps.ctx.formula(free_big),
                                steps.ctx.formula(pay.labels["Big"])))
    assert solve(unsound) == "SAT"     # the solver "forgets" Big, and a large payment slips by


def test_End_is_never_an_ordinary_label():
    from src.automata.symbolic_dfa import END, GProp
    _, _, relation = setup(SOURCE)
    step = relation.schema_steps(frozenset({"who"}), frozenset({"who", "amount"}))[0]
    assert step.enabled(GProp(END)) == T.FALSE


def test_a_rebind_reads_the_stored_value():
    """A port on an already-bound register is x@r: a different value is not an event."""
    _, _, relation = setup(SOURCE)
    step = relation.schema_steps(frozenset({"who"}), frozenset({"who"}))
    assert all(dict(s.ports)["who"].name == "x@who" for s in step if s.schema == "Open")
