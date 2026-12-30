"""`repairs`: a condition the solver cannot translate is never called unsatisfiable.

The z3 translator has no list membership (`x in some_list`, M14). Asked whether such a
condition can hold, the check must answer "not proven unsatisfiable" rather than raise: a
raise inside a refusal's explanation ended an episode (sneaky-sasquatch case_021).
"""

import pytest

from src.core import theory_ast as T
from src.core.sorts import INT, STRING
from src.explain.repairs import _unsatisfiable
from src.offlineProcessor.theory_z3 import is_satisfiable


def test_list_membership_is_not_called_unsatisfiable():
    member = T.InList(T.Var("nutrient", STRING, T.LOCAL), T.Var("deficient", STRING, T.LIST))
    with pytest.raises(NotImplementedError):        # the translator itself cannot take it
        is_satisfiable(member)
    assert _unsatisfiable(member) is False
    assert _unsatisfiable(T.And((member, T.Not(member)))) is False


def test_a_translatable_contradiction_is_unsatisfiable():
    x = T.Var("item_value", INT, T.LOCAL)
    both = T.And((T.Cmp(">", x, T.Const(2000, INT)), T.Cmp("==", x, T.Const(1780, INT))))
    assert _unsatisfiable(both) is True
