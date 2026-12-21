"""The arms that keep their quantifiers, answered by Z3 online.

They exist to measure what quantifier elimination saves, so each must decide exactly what
the default does, reach the solver where the default does not, and stay out of the default's
way: an artifact says which arm built it, and a monitor opened for another arm refuses it.
`closed` must also really keep its quantifiers, and stop rounds early without eliminating.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import z3
from src import api
from src.artifact.bundle import ARM_SUFFIX
from src.cli import ERROR, OK, main
from src.core.sorts import BOOL, INT, REAL, STRING
from src.offlineProcessor.cache import COMPILER_VERSION
from src.offlineProcessor.closed_coreach import ATOM_PREFIX
from src.offlineProcessor.reduce import has_quantifier
from src.offlineProcessor.table import free_constants
from src.onlineProcessor.result import Decision
from tests.explain_policies import SMALL_CONFIRM
from tests.policy_generator import generate

ROOT = Path(__file__).resolve().parents[1]
BUDGET = (ROOT / "bench" / "budget.policy").read_text()
#: An enum that only a local has: nothing but the binder can name it.
ENUM_LOCAL = """
policy EnumLocal {
  id : String
  sort Colour = {red, blue}
  register amount : Int

  event Open[↓amount](local tone : Colour)
    well_formed amount > 0
  eventLabel Open[↓amount] matches Open when tone == red
  event Close[↑amount](local tone : Colour)
    well_formed amount > 1
  eventLabel Close[↑amount] matches Close when tone == blue

  formula G(Open[↓amount] implies F Close[↑amount])
}
"""
SOURCES = {"small": SMALL_CONFIRM, "budget": BUDGET, "enum_local": ENUM_LOCAL,
           "owner_release": (ROOT / "examples" / "owner_release.policy").read_text(),
           "file_access": (ROOT / "examples" / "file_access.policy").read_text(),
           "findings": (ROOT / "policies" / "mantra" / "sneaky_sasquatch"
                        / "sasquatch_findings.policy").read_text(),
           **{f"generated-{seed}": generate(seed) for seed in (3, 11, 17)}}
KEPT = ("closed", "noqe")
INTS = (0, 1, 5, 101, 5000)
STRINGS = ("", "s", "/accounts/1/transfers")


def domain(sort) -> tuple:
    if sort == BOOL:
        return (False, True)
    if sort in (INT, REAL):
        return INTS
    return STRINGS if sort == STRING else sort.members


def stores(table, limit: int = 12):
    for mask in sorted({mask for _, mask in table.entries}, key=sorted):
        names = sorted(mask)
        for values in itertools.islice(
                itertools.product(*(domain(table.sorts[r]) for r in names)), limit):
            yield dict(zip(names, values, strict=True))


def through_disk(artifact, folder: Path):
    path = folder / "artifact.json"
    api.save_artifact(artifact, path)
    return api.load_artifact(path, source=artifact.source)


@pytest.mark.parametrize("arm", KEPT)
@pytest.mark.parametrize("name", sorted(SOURCES))
def test_every_arm_decides_alike_after_a_round_trip_through_disk(name, arm, tmp_path):
    source = SOURCES[name]
    kept = through_disk(api.compile_policy(source, explain=False, arm=arm), tmp_path)
    reduced = api.compile_policy(source, explain=False)
    assert kept.arm == arm and reduced.arm == "qe"
    assert kept.table.entries.keys() == reduced.table.entries.keys()
    for store in stores(reduced.table):
        for q in reduced.table.states:
            for slice_id in ("s", "u"):
                assert kept.table.query(q, store, slice_id, timeout_ms=30_000) == \
                    reduced.table.query(q, store, slice_id), (name, q, store, slice_id)


@pytest.mark.parametrize("arm", KEPT)
def test_the_arm_reaches_the_solver_where_the_default_does_not(arm, tmp_path):
    kept = through_disk(api.compile_policy(BUDGET, explain=False, arm=arm), tmp_path)
    reduced = api.compile_policy(BUDGET, explain=False)
    queries = [(q, store) for store in stores(reduced.table) for q in reduced.table.states]
    assert not any(reduced.table.decide(q, store, "s")[1] for q, store in queries)
    assert any(kept.table.decide(q, store, "s", timeout_ms=30_000)[1] for q, store in queries)


def test_closed_keeps_explicit_quantifiers_and_leaves_no_atom_behind():
    table = api.compile_policy(BUDGET, explain=False, arm="closed").table
    assert any(has_quantifier(entry) for entry in table.entries.values())
    for entry in table.entries.values():
        names = free_constants(entry)
        assert not [n for n in names if n.startswith(ATOM_PREFIX)]
        assert all(n.startswith(("x@", "s@id")) for n in names), sorted(names)


def test_closed_never_runs_the_rounds_the_renaming_arm_must():
    source = SOURCES["budget"]
    closed = api.compile_policy(source, explain=False, arm="closed").table.stats
    renamed = api.compile_policy(source, explain=False, arm="noqe").table.stats
    assert closed.rounds < renamed.rounds and closed.early_stops == closed.masks


def test_closed_eliminates_nothing_offline():
    """`simplify` on an `∃` would turn `∃l. l == x ...` into a formula in `x` alone."""
    source = """
    policy Defined {
      id : String
      register cap : Int
      event Open[↓cap](local copy : Int)
        well_formed copy == cap and copy > 0
      eventLabel Open[↓cap] matches Open when true
      formula F Open[↓cap]
    }
    """
    table = api.compile_policy(source, explain=False, arm="closed").table
    entry = table.entries[(table.states[0], frozenset())]
    assert has_quantifier(entry) and not z3.is_true(entry)


def test_the_default_artifact_is_not_marked():
    artifact = api.compile_policy(SMALL_CONFIRM, explain=False)
    assert artifact.key["compiler"] == COMPILER_VERSION
    assert "arm" not in artifact.summary()


def test_the_default_document_has_no_bound_enums():
    from src.artifact.bundle import to_document
    assert "bound_enums" not in to_document(
        api.compile_policy(ENUM_LOCAL, explain=False))["table"]


@pytest.mark.parametrize("arm", KEPT)
def test_the_arm_is_marked_and_keeps_the_mark_on_disk(arm, tmp_path):
    artifact = through_disk(api.compile_policy(SMALL_CONFIRM, explain=False, arm=arm),
                            tmp_path)
    assert artifact.key["compiler"] == COMPILER_VERSION + ARM_SUFFIX[arm]
    assert artifact.summary()["arm"] == arm


@pytest.mark.parametrize("arm", KEPT)
@pytest.mark.parametrize("options", [{}, {"explain": False, "objectives": ("Eventually(Big)",)}])
def test_the_arm_refuses_the_tables_it_does_not_cover_yet(options, arm):
    with pytest.raises(ValueError, match="extendability table only"):
        api.compile_policy(SMALL_CONFIRM, arm=arm, **options)


def test_an_unknown_arm_is_refused():
    with pytest.raises(ValueError, match="no arm"):
        api.compile_policy(SMALL_CONFIRM, arm="nope")


def test_a_monitor_opened_for_another_arm_refuses():
    kept = api.compile_policy(SMALL_CONFIRM, explain=False, arm="closed")
    reduced = api.compile_policy(SMALL_CONFIRM, explain=False)
    with pytest.raises(ValueError, match="open it with --arm closed"):
        api.open_monitor(kept)
    with pytest.raises(ValueError, match="open it with --arm closed"):
        api.open_monitor(kept, arm="noqe")
    with pytest.raises(ValueError, match="open it with --arm qe"):
        api.open_monitor(reduced, arm="closed")


def test_a_timeout_is_unknown_never_a_verdict():
    kept = api.compile_policy(SMALL_CONFIRM, explain=False, arm="closed")

    class GaveUp:
        exact = True

        def check(self, state):
            return None

    monitor = api.open_monitor(kept, arm="closed")
    monitor.extendability = GaveUp()
    result = api.check(monitor, '{"id": "t", "action": "Transfer", '
                                '"payload": {"amount": 50}, "locals": {"limit": 100}}')
    assert result.decision == Decision.UNKNOWN_SOLVER and not result.accepted


def test_the_command_line_needs_the_arm_on_both_sides(tmp_path, capsys):
    policy = tmp_path / "small.policy"
    policy.write_text(SMALL_CONFIRM)
    artifact = tmp_path / "small.json"
    reply = ('{"id": "t", "action": "Transfer", "payload": {"amount": 50}, '
             '"locals": {"limit": 100}}')
    assert main(["compile", str(policy), "-o", str(artifact), "--arm", "closed"]) == ERROR
    assert "extendability table only" in capsys.readouterr().err
    assert main(["compile", str(policy), "-o", str(artifact), "--no-explain",
                 "--arm", "closed"]) == OK
    assert main(["check", str(artifact), reply, "--no-explain"]) == ERROR
    assert "--arm closed" in capsys.readouterr().err
    assert main(["check", str(artifact), reply, "--arm", "closed"]) == OK
