"""A declared slice id: `id : S`, or a tuple `id : (n0 : S0, ...)` read as `id[i]`.

A tuple id is the sequence's key and its facts at once: the components are fixed by the
first event, so they are parameters of every table entry like `id` always was — no port,
no register, no bit in the mask — and an explanation can never offer a different value for
one. Every policy declares its id, as it declares its registers; `id : String` is the plain id.
"""

from __future__ import annotations

import json

import pytest
from src import api
from src.artifact.bundle import load, save
from src.core.diagnostics import E_SLICE_ID, DiagnosticError
from src.core.events import RawEvent
from src.core.policy import PLAIN_SLICE_KEY, SliceKey
from src.core.sorts import INT, STRING, Sort
from src.ingest import decode_event
from src.onlineProcessor.result import Decision
from src.parser.parse import parse
from src.parser.pretty import policy as pretty
from src.parser.typecheck import check

TIER = Sort("Tier", ("regular", "gold"))

#: Bags on a reservation whose key carries the passengers and the owner's tier: the
#: non-free bags are exactly those above the allowance (1 per passenger, 2 for gold).
BAGS = """
policy Bags {
  sort Tier = { regular, gold }
  id : (reservation : String, passengers : Int, tier : Tier)

  event add_bags[](local total : Int, local nonfree : Int)
    well_formed total >= 0 and nonfree >= 0 and nonfree <= total
  eventLabel AddBags[] matches add_bags when true
  eventLabel Allowance[] matches add_bags
    when (id[2] == regular and ((total <= id[1] and nonfree == 0)
                                or (total > id[1] and nonfree == total - id[1])))
      or (id[2] == gold and ((total <= 2 * id[1] and nonfree == 0)
                             or (total > 2 * id[1] and nonfree == total - 2 * id[1])))

  formula G(AddBags[] implies Allowance[])
}
"""

#: Extendability that depends on a component: an upgrade obliges a later confirmation, and
#: only a gold sequence can ever confirm.
UPGRADE = """
policy Upgrade {
  sort Tier = { regular, gold }
  id : (String, Tier)

  event upgrade[]()
    well_formed true
  eventLabel Upgrade[] matches upgrade when true
  event confirm[]()
    well_formed true
  eventLabel Confirm[] matches confirm when id[1] == gold

  formula G(Upgrade[] implies F Confirm[])
}
"""


def bags(sid: tuple, total: int, nonfree: int) -> RawEvent:
    return RawEvent(sid, "add_bags", {}, {"total": total, "nonfree": nonfree})


@pytest.fixture(scope="module")
def bags_artifact():
    return api.compile_policy(BAGS, k_max=2)


# --- the language ---------------------------------------------------------------------------


def test_the_declaration_and_id_i_round_trip_through_the_printer():
    printed = pretty(parse(BAGS))
    assert "id : (reservation : String, passengers : Int, tier : Tier)" in printed
    assert "id[1]" in printed and "id[2]" in printed
    assert pretty(parse(printed)) == printed


def test_the_checked_policy_carries_the_key():
    key = check(parse(BAGS)).slice_key
    assert key == SliceKey((("reservation", STRING), ("passengers", INT), ("tier", TIER)), True)


def test_every_policy_declares_its_id():
    source = BAGS.replace("  id : (reservation : String, passengers : Int, tier : Tier)\n", "")
    with pytest.raises(DiagnosticError) as raised:
        parse(source)
    assert [d.code for d in raised.value.diagnostics] == [E_SLICE_ID]
    assert "does not declare its slice id" in raised.value.diagnostics[0].message


def test_id_string_is_the_plain_id():
    source = BAGS.replace("(reservation : String, passengers : Int, tier : Tier)", "String")
    source = source.replace("id[1]", "1").replace("id[2] == regular", "true") \
        .replace("id[2] == gold", "false")
    assert check(parse(source)).slice_key == PLAIN_SLICE_KEY


def test_a_plain_declared_id_of_another_sort():
    checked = check(parse("""
policy P {
  id : Int
  event e[]()
    well_formed id > 0
  eventLabel E[] matches e when true
  formula G(E[])
}"""))
    assert checked.slice_key == SliceKey((("", INT),), False)


@pytest.mark.parametrize("change,message", [
    (("id[1]", "id"), "the slice id is a tuple"),
    (("id[1]", "id[3]"), "id[3] is out of range"),
    (("id[1]", "total[0]"), "only the slice id can be indexed"),
    (("  id : (reservation", "  id : (reservation : String)\n  id : (reservation"),
     "declared more than once"),
    (("tier : Tier)", "reservation : Tier)"), "named twice"),
])
def test_static_errors(change, message):
    with pytest.raises(DiagnosticError) as raised:
        check(parse(BAGS.replace(*change, 1)))
    assert any(d.code == E_SLICE_ID and message in d.message
               for d in raised.value.diagnostics)


def test_indexing_a_plain_id_is_an_error():
    with pytest.raises(DiagnosticError) as raised:
        check(parse("""
policy P {
  id : String
  event e[]()
    well_formed id[0] == "x"
  eventLabel E[] matches e when true
  formula G(E[])
}"""))
    assert any("not a tuple" in d.message for d in raised.value.diagnostics)


# --- the monitor -----------------------------------------------------------------------------


def test_components_are_read_from_the_events_id(bags_artifact):
    monitor = api.open_monitor(bags_artifact)
    one_gold, two_regular = ("FQ8APE", 1, "gold"), ("M20IZO", 2, "regular")
    assert api.check(monitor, bags(one_gold, 3, 1)).accepted          # 2 free
    assert not api.check(monitor, bags(one_gold, 3, 3)).accepted       # charged for free bags
    assert api.check(monitor, bags(two_regular, 3, 1)).accepted        # 2 free
    assert not api.check(monitor, bags(two_regular, 2, 1)).accepted


def test_each_tuple_is_its_own_sequence(bags_artifact):
    monitor = api.open_monitor(bags_artifact)
    assert api.check(monitor, bags(("R", 1, "gold"), 2, 0)).accepted
    assert api.check(monitor, bags(("R", 1, "regular"), 2, 1)).accepted
    assert set(monitor.table.states) == {("R", 1, "gold"), ("R", 1, "regular")}


@pytest.mark.parametrize("sid", ["FQ8APE", ("FQ8APE", 1), ("FQ8APE", "1", "gold"),
                                 ("FQ8APE", 1, "silver"), ("FQ8APE", True, "gold")])
def test_an_id_that_does_not_fit_the_declaration_is_refused(bags_artifact, sid):
    monitor = api.open_monitor(bags_artifact)
    result = api.check(monitor, bags(sid, 0, 0))
    assert result.decision is Decision.REJECT_SHAPE and result.codes == (E_SLICE_ID,)


def test_extendability_reads_a_component():
    """The same `upgrade`, two keys: only a gold sequence can ever discharge `F Confirm`,
    so the table entry reads id[1] and refuses the regular one at S5."""
    monitor = api.open_monitor(api.compile_policy(UPGRADE, k_max=2))
    assert api.check(monitor, RawEvent(("a", "gold"), "upgrade", {}, {})).accepted
    refused = api.check(monitor, RawEvent(("b", "regular"), "upgrade", {}, {}))
    assert refused.decision is Decision.REJECT_TEMPORAL and refused.stage == "S5"


def test_the_blocking_core_names_the_component():
    monitor = api.open_monitor(api.compile_policy(UPGRADE, k_max=2))
    refused = api.check(monitor, RawEvent(("b", "regular"), "upgrade", {}, {}))
    values = refused.feedback.blocking.values
    assert [(b.register, b.value) for b in values] == [("id[1]", "regular")]


def test_an_explanation_never_varies_the_id(bags_artifact):
    """The model can only change its own values: every alternative keeps the key, and the
    one offered for the refused action is itself accepted."""
    monitor = api.open_monitor(bags_artifact)
    sid = ("FQ8APE", 1, "gold")
    refused = api.check(monitor, bags(sid, 3, 3))
    fb = refused.feedback
    assert all(a.event is None or a.event.slice_id == sid for a in fb.alternatives)
    now = fb.outcome.now.event
    assert now.slice_id == sid and now.action == "add_bags"
    assert api.check(monitor, now, commit=False).accepted


# --- artifacts and traces --------------------------------------------------------------------


def test_the_artifact_round_trips(bags_artifact, tmp_path):
    path = tmp_path / "bags.artifact"
    save(bags_artifact, path)
    loaded = load(path, source=BAGS)
    assert loaded.policy.slice_key == bags_artifact.policy.slice_key
    document = json.loads(path.read_text())
    assert document["policy"]["slice_key"]["tuple"] is True
    monitor = api.open_monitor(loaded)
    assert api.check(monitor, bags(("FQ8APE", 1, "gold"), 3, 1)).accepted
    refused = api.check(monitor, bags(("FQ8APE", 1, "gold"), 3, 3))
    assert refused.decision is Decision.REJECT_TEMPORAL
    assert refused.feedback.outcome.now.event.slice_id == ("FQ8APE", 1, "gold")


def test_a_plain_policy_artifact_has_no_slice_entries(tmp_path):
    source = """
policy P {
  id : String
  event e[]()
    well_formed true
  eventLabel E[] matches e when true
  formula G(E[])
}"""
    path = tmp_path / "p.artifact"
    save(api.compile_policy(source, k_max=1), path)
    text = path.read_text()
    assert '"slice_key"' not in text and '"slice"' not in text


def test_a_json_trace_gives_a_tuple_id_as_an_array(bags_artifact):
    view = bags_artifact.policy
    event = decode_event(json.dumps({"id": ["FQ8APE", 1, "gold"], "action": "add_bags",
                                     "locals": {"total": 3, "nonfree": 1}}), view)
    assert event.slice_id == ("FQ8APE", 1, "gold")
    with pytest.raises(DiagnosticError):
        decode_event(json.dumps({"id": "FQ8APE", "action": "add_bags",
                                 "locals": {"total": 3, "nonfree": 1}}), view)
