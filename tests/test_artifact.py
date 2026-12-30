"""M10: the artifact carries everything the online phase reads, and nothing is re-derived.

Four claims, each a test:

1. **Every stored piece round-trips** — policy view, automaton, letters map, obligations
   and tables decode to values equal to what was encoded (tables: equivalent formulas).
2. **A monitor opened from an artifact decides and explains exactly like the in-memory
   one**, at every configuration an explicit oracle reaches, on named and generated
   policies — after a trip through JSON text.
3. **Opening and using it derives nothing and needs no compiler**: in a fresh process, with
   every derivation function replaced by one that raises, no parser, automaton or Spot
   module is imported, and check, explain, guidance and outlook all still answer.
4. **A wrong artifact is refused** — another format, compiler or policy, or an edited one.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import z3
from src import api
from src.artifact import codec
from src.artifact.build import assemble, parse_objective
from src.artifact.bundle import FORMAT, from_document, to_document
from src.core.diagnostics import DiagnosticError
from src.core.policy import PolicyView
from src.explain import MissingTableError
from src.explain.render_llm import visible
from src.ingest import task_block
from src.offlineProcessor.baseline import ExplicitOracle
from src.offlineProcessor.cache import E_ARTIFACT_FORMAT, E_ARTIFACT_MISMATCH
from src.offlineProcessor.letters import (
    action_letters,
    action_objective,
    action_objective_id,
    with_hidden_labels,
)
from src.offlineProcessor.objective import Eventually, ObjectiveError, WithinK
from src.onlineProcessor.monitor import build
from tests.explain_policies import COUNTDOWN, FINITE, OWNER_RELEASE, SMALL_CONFIRM, load
from tests.policy_generator import SLICE_IDS, generate, seeds

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.policy"))


# Every theory construct the codec encodes: a non-integral Real (`0.1` is not a float), Neg,
# arithmetic, a string, an enum set, a regex, a Bool local read as a formula, and `id`.
EVERY_NODE = """
policy EveryNode {
  id : String
  sort Channel = { Wire, ACH, Internal }
  register amount : Real
  register path : String

  event Pay[↓amount, ↓path](local fee : Real, local ch : Channel, local ok : Bool,
                            local n : Int)
    well_formed amount > 0.1 and fee >= -2.5 and amount - fee * 2 > n % 3
                and ch in [Wire, ACH] and path in re"/a/[0-9]+" and ok
                and path != "x" and id != "blocked"
  eventLabel Pay[↓amount, ↓path] matches Pay when true
  eventLabel Big[↓amount] matches Pay when amount > 1000.25 or not ok

  event Confirm[↑amount]()
    well_formed amount < 999.5
  eventLabel Confirm[↑amount] matches Confirm when true

  formula G(Big[↓amount] implies F Confirm[↑amount])
}
"""


def through_json(artifact):
    """What another process would load: the document as text and back."""
    return from_document(json.loads(json.dumps(to_document(artifact))),
                         source=artifact.source)


def equivalent(a, b) -> bool:
    solver = z3.Solver()
    solver.add(a != b)
    return solver.check() == z3.unsat


# --- 1. round trips ----------------------------------------------------------------------------


@pytest.mark.parametrize("source", [p.read_text() for p in EXAMPLES] + sorted(FINITE.values())
                         + [EVERY_NODE] + [generate(s) for s in range(12)],
                         ids=[p.stem for p in EXAMPLES] + sorted(FINITE) + ["EveryNode"]
                         + [f"gen{s}" for s in range(12)])
def test_the_policy_view_and_automaton_round_trip(source):
    policy, compiled = load(source)
    view = PolicyView.of(with_hidden_labels(policy))
    document = json.loads(json.dumps(codec.view_to(view)))
    assert codec.view_from(document) == view
    # Equality alone would pass `Decimal("0.5") == 0.5`; encoding again must give the same text.
    assert codec.view_to(codec.view_from(document)) == document
    for name, schema in view.event_table.items():       # the lookups agree with the checker
        assert policy.event_table[name] == schema
    assert view.formula_propositions == policy.formula_propositions

    dfa = compiled.dfa
    stored, structural = codec.dfa_from(json.loads(json.dumps(codec.dfa_to(dfa, frozenset()))))
    assert stored == dfa and structural == frozenset()

    letters = action_letters(view)
    assert codec.letters_from(json.loads(json.dumps(codec.letters_to(letters)))) == letters


def test_an_edited_automaton_is_refused():
    _, compiled = load(SMALL_CONFIRM)
    document = codec.dfa_to(compiled.dfa, frozenset())
    document["terminal"] = []
    with pytest.raises(codec.CodecError):
        codec.dfa_from(document)


@pytest.fixture(scope="module")
def small():
    policy, compiled = load(SMALL_CONFIRM)
    artifact = assemble(SMALL_CONFIRM, policy, compiled.dfa, k_max=3,
                        objectives=("Eventually(Confirm)", "WithinK(Confirm, 2)"))
    return policy, compiled, artifact


def test_every_table_round_trips(small):
    _, _, artifact = small
    loaded = through_json(artifact)
    pairs = [(artifact.table, loaded.table)]
    pairs += [(artifact.objectives[k], loaded.objectives[k]) for k in artifact.objectives]
    ex, lx = artifact.explanations, loaded.explanations
    assert set(ex.tables) == set(lx.tables)
    pairs += [(ex.tables[k], lx.tables[k]) for k in ex.tables]
    for built, read in pairs:
        assert built.served().keys() == read.entries.keys()
        assert built.entry == read.entry and built.objective == read.objective
        for key in read.entries:
            assert equivalent(built.entries[key], read.entries[key]), key
    assert lx.obligations == ex.obligations and lx.letters == ex.letters
    assert loaded.policy == artifact.policy and loaded.dfa == artifact.dfa
    assert loaded.objective_labels == artifact.objective_labels


def test_the_artifact_holds_every_table_an_explanation_reads(small):
    _, _, artifact = small
    ex = artifact.explanations
    for action in artifact.policy.event_table:
        assert action_objective_id(action) in ex.tables
        for k in range(1, ex.k_max + 1):
            assert action_objective_id(action, k) in ex.tables
    assert len(ex.tables) == len(artifact.policy.event_table) * (ex.k_max + 1)


# --- 2. the artifact monitor is the in-memory monitor ------------------------------------------


def summary(result) -> dict:
    """A decision and its explanation, minus the solver's free choice of example values."""
    out = {"decision": str(result.decision), "stage": getattr(result, "stage", None),
           "codes": getattr(result, "codes", ()),
           "labels": sorted(visible(getattr(result, "labels", ())))}
    fb = getattr(result, "feedback", None)
    if fb is not None:
        o = fb.outcome
        out["feedback"] = {
            "labels": sorted(fb.labels), "edge": fb.edge, "omitted": fb.omitted,
            "blocking": None if fb.blocking is None else
            (fb.blocking.status, sorted(b.register for b in fb.blocking.values)),
            "owed": (fb.owed_after, fb.owed_now),
            "outcome": None if o is None else
            (o.kind, o.deadline, sorted(p.actions for p in o.paths),
             sorted(a.action for a in o.first_steps),
             None if o.now is None else o.now.action),
            "alternatives": sorted((a.rank, a.action, tuple(sorted(visible(a.labels))))
                                   for a in fb.alternatives)}
    return out


def at(monitor, state):
    monitor.table = monitor.table.with_slice(state.slice_id, state)
    return monitor


COUNTS = {"compared": 0, "explained": 0}


def check_equivalence(source: str, depth: int = 2, k_max: int = 3, domains=None) -> int:
    policy, compiled = load(source)
    artifact = through_json(assemble(source, policy, compiled.dfa, k_max=k_max))
    oracle = ExplicitOracle(with_hidden_labels(policy), compiled.dfa, domains)
    compared = 0
    for slice_id in SLICE_IDS:
        for state in oracle.reachable(depth, slice_id):
            memory = at(build(policy, compiled, explain=True, explain_k_max=k_max), state)
            stored = at(api.open_monitor(artifact), state)
            for event in oracle.events(state):
                found = summary(stored.would_accept(event))
                assert found == summary(memory.would_accept(event)), (str(state), str(event))
                COUNTS["compared"] += 1
                COUNTS["explained"] += "feedback" in found
            assert len(api.guidance(stored, slice_id).alternatives) == len(
                memory.explainer.guidance(state).alternatives)
            compared += 1
    return compared


@pytest.mark.parametrize("name", sorted(FINITE))
def test_named_policies_decide_and_explain_identically(name):
    assert check_equivalence(FINITE[name]) > 0


def test_the_equivalence_compared_explanations():
    """Not vacuous: temporal rejections with feedback were among the decisions compared."""
    before = COUNTS["explained"]
    check_equivalence(COUNTDOWN)
    assert COUNTS["explained"] > before


def test_owner_release_decides_and_explains_identically():
    assert check_equivalence(OWNER_RELEASE, domains={"String": ("", "s", "u")}) > 0


@pytest.mark.parametrize("seed", seeds(12, every=4))
def test_generated_policies_decide_and_explain_identically(seed):
    assert check_equivalence(generate(seed), depth=1) > 0


def test_registered_objectives_are_served_from_the_artifact(small):
    policy, compiled, artifact = small
    goals = (Eventually("Confirm"), WithinK("Confirm", 2))
    memory = build(policy, compiled, objectives=goals)
    stored = api.open_monitor(through_json(artifact))
    decisions = set()
    for amount, limit in ((50, 1), (50, 100), (1500, 2000)):
        reply = json.dumps({"id": "t", "action": "Transfer", "payload": {"amount": amount},
                            "locals": {"limit": limit}})
        for goal in goals:
            found = summary(api.would_accept(stored, reply, require=goal.id))
            assert found == summary(memory.would_accept(
                api.read_events(reply, policy)[0], require=goal.id))
            decisions.add((found["decision"], found["codes"]))
    # Not vacuous: a compliant completion exists after Transfer(1500), but no Confirm can
    # follow it (Confirm needs amount < 1000) — only the objective's own table says so.
    assert ("REJECT_TEMPORAL", ("E_OBJECTIVE_UNREACHABLE",)) in decisions
    assert ("ACCEPT", ()) in decisions


# --- 3. nothing is derived, no compiler is imported --------------------------------------------


PROBE = r"""
import json, sys
import src.offlineProcessor.letters as L
import src.explain.feedback as F
import src.explain.obligations as O

def derived(*args, **kwargs):
    raise AssertionError("derived at runtime")

for module in (L, F):
    for name in ("letters_of", "unlabelled_actions", "action_letters", "with_hidden_labels",
                 "action_objective"):
        if hasattr(module, name):
            setattr(module, name, derived)
O.LetterGraph.__init__ = derived
F.LetterGraph = derived

from src import api
session = api.Session.open(sys.argv[1], source=open(sys.argv[2]).read())
before = set(session.artifact.explanations.tables.decoded)
first = session.check('{"id": "s", "action": "Start", "payload": {"c": "G"}}')
plain = session.artifact.explanations.tables.decoded
rejected = session.check('{"id": "s", "action": "Fire", "payload": {"c": "G"}}')
guide = session.guidance("s")
outlook = session.outlook("s", "Fire")
heavy = sorted(m for m in sys.modules if m.startswith(
    ("spot", "ltlf2dfa", "src.parser", "src.automata", "src.artifact.build",
     "src.offlineProcessor.objective", "src.offlineProcessor.coreach")))
print(json.dumps({
    "heavy": heavy, "before": sorted(before), "after_accept": sorted(plain),
    "accepted": first.accepted, "decision": str(rejected.decision),
    "prose": api.render(rejected), "deadline": outlook.deadline,
    "guide": api.to_text(guide)}))
"""


def test_a_loaded_artifact_runs_with_nothing_derived_and_no_compiler(tmp_path):
    path, source = tmp_path / "countdown.json", tmp_path / "countdown.policy"
    source.write_text(COUNTDOWN)
    api.save_artifact(api.compile_policy(COUNTDOWN), path)
    out = subprocess.run([sys.executable, "-c", PROBE, str(path), str(source)],
                         capture_output=True, text=True, cwd=ROOT, check=True)
    found = json.loads(out.stdout)
    assert found["heavy"] == []
    assert found["before"] == [] and found["after_accept"] == []   # tables decoded lazily
    assert found["accepted"] and found["decision"] == "REJECT_TEMPORAL"
    assert "This call is not allowed yet: 3 other steps must come first." in found["prose"]
    assert found["deadline"] == 4
    assert "Step() [labels: Step]" in found["guide"]


def test_an_explainer_with_stored_tables_never_builds_one(small):
    _, _, artifact = small
    monitor = api.open_monitor(artifact)
    with pytest.raises(MissingTableError):
        monitor.explainer.objective_table("Transfer", artifact.explanations.k_max + 1)
    with pytest.raises(ValueError, match="k_max=3"):
        api.open_monitor(artifact, explain_k_max=4)


def test_the_objective_id_is_the_objectives_own(small):
    policy = with_hidden_labels(small[0])
    for action in policy.event_table:
        for k in (None, 1, 2, 5):
            assert action_objective_id(action, k) == action_objective(policy, action, k).id


# --- 4. refusals ----------------------------------------------------------------------------


def codes(error: DiagnosticError) -> tuple[str, ...]:
    return error.codes


def test_a_wrong_artifact_is_refused(small, tmp_path):
    _, _, artifact = small
    document = to_document(artifact)
    with pytest.raises(DiagnosticError) as info:
        from_document(document, source=COUNTDOWN)
    assert codes(info.value) == (E_ARTIFACT_MISMATCH,)

    edited = json.loads(json.dumps(document))
    edited["source"] += "\n// edited"
    with pytest.raises(DiagnosticError) as info:
        from_document(edited)
    assert codes(info.value) == (E_ARTIFACT_FORMAT,)

    for field, value, code in (("format", "steergen-coreach/2", E_ARTIFACT_FORMAT),
                               ("compiler", "0.0.0", E_ARTIFACT_MISMATCH)):
        other = json.loads(json.dumps(document))
        other["key"][field] = value
        with pytest.raises(DiagnosticError) as info:
            from_document(other)
        assert codes(info.value) == (code,)

    garbage = tmp_path / "garbage.json"
    garbage.write_text("{not json")
    with pytest.raises(DiagnosticError) as info:
        api.load_artifact(garbage)
    assert codes(info.value) == (E_ARTIFACT_FORMAT,)
    assert document["key"]["format"] == FORMAT


def test_an_artifact_without_explanations_still_monitors(tmp_path):
    artifact = api.compile_policy(SMALL_CONFIRM, explain=False)
    assert artifact.explanations is None
    monitor = api.open_monitor(through_json(artifact))
    assert monitor.explainer is None
    rejected = api.check(monitor, '{"id": "t", "action": "Transfer", "payload": '
                                  '{"amount": 5000}, "locals": {"limit": 1}}')
    assert str(rejected.decision) == "REJECT_TEMPORAL" and rejected.feedback is None
    with pytest.raises(ValueError, match="without explanations"):
        api.open_monitor(artifact, explain=True)


# --- the library interface -----------------------------------------------------------------


def test_the_session_api(small):
    _, _, artifact = small
    session = api.Session(through_json(artifact))
    big = '{"id": "t", "action": "Transfer", "payload": {"amount": 5000}, "locals": {"limit": 1}}'
    ok = '{"id": "t", "action": "Transfer", "payload": {"amount": 50}, "locals": {"limit": 100}}'

    assert session.would_accept(ok).accepted and session.monitor.history == []
    explained = session.explain(big)
    assert not explained.accepted and explained.feedback is not None
    assert explained.to_dict()["feedback"]["blocking_values"]["values"][0]["register"] == \
        "amount"
    assert "With amount = 5000" in explained.prose()
    assert session.monitor.history == []

    assert session.check(ok).accepted and len(session.monitor.history) == 1
    assert session.end("t").accepted
    assert session.check(ok).accepted                  # id "t" reused: a new sequence
    assert session.monitor.state_of("t").store["amount"] == 50
    assert session.end().accepted

    assert "@" not in session.task_block()             # hidden labels are never shown
    results = api.Session(artifact).replay(api.read_events(f"[{ok}, {big}]", artifact.policy))
    assert [r.accepted for r in results] == [True, False]


def test_guidance_and_outlook(small):
    _, _, artifact = small
    session = api.Session(artifact)
    guide = session.guidance("fresh")
    assert {a.action for a in guide.alternatives} >= {"Transfer", "End"}
    assert "## Valid next actions now" in api.to_text(guide)
    assert api.to_data(guide)["valid_next_actions"]
    outlook = session.outlook("fresh", "Confirm")
    assert outlook is not None and outlook.kind in ("NOW", "WITHIN")
    with pytest.raises(KeyError):
        session.outlook("fresh", "Nope")


def test_hidden_labels_stay_out_of_the_contract():
    policy, _ = load(FINITE["Quiet"])
    view = PolicyView.of(with_hidden_labels(policy))
    assert any(label.startswith("@") for label in view.propositions)
    assert "@" not in task_block(view)


def test_objectives_parse_from_their_ids():
    assert parse_objective("Eventually(Confirm)") == Eventually("Confirm")
    assert parse_objective("Eventually(B|A)") == Eventually(("A", "B"))
    assert parse_objective(" WithinK( Confirm , 3 ) ") == WithinK("Confirm", 3)
    for goal in (Eventually("Confirm"), Eventually(("A", "B")), WithinK("Confirm", 2)):
        assert parse_objective(goal.id) == goal
    for bad in ("Eventually(A, 2)", "WithinK(A)", "Often(A)"):
        with pytest.raises(ObjectiveError):
            parse_objective(bad)


REGEX_PROBE = r"""
import json, sys
import src.core.regex_dfa as D

def derived(*args, **kwargs):
    raise AssertionError("a regex DFA was built at runtime")

D.build = derived
from src import api
session = api.Session.open(sys.argv[1])
good = session.would_accept('{"id": "s", "action": "Approve", "payload": {"account": "acct-12"}}')
bad = session.would_accept('{"id": "s", "action": "Approve", "payload": {"account": "acct-x"}}')
print(json.dumps({"good": good.accepted, "bad": bad.accepted, "stage": str(bad.decision)}))
"""


def test_a_loaded_artifact_matches_regexes_with_its_stored_automata(tmp_path):
    source = (ROOT / "examples" / "approve_before_pay.policy").read_text()
    path = tmp_path / "approve.json"
    artifact = api.compile_policy(source)
    api.save_artifact(artifact, path)
    stored = json.loads(path.read_text())["regexes"]
    assert [r["pattern"] for r in stored] == ["acct-[0-9]+"]
    out = subprocess.run([sys.executable, "-c", REGEX_PROBE, str(path)],
                         capture_output=True, text=True, cwd=ROOT, check=True)
    # `Approve` is well-formed only for an account matching the pattern (S3b): the stored
    # DFA decided both, and building one would have raised.
    found = json.loads(out.stdout)
    assert found["good"] and not found["bad"] and found["stage"] == "REJECT_LOCAL"
