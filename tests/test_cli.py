"""M10: the command line. Each command's output and exit status, on one small artifact."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from src.cli import ERROR, OK, REJECTED, main
from tests.explain_policies import SMALL_CONFIRM

ROOT = Path(__file__).resolve().parents[1]
BIG = '{"id": "t", "action": "Transfer", "payload": {"amount": 5000}, "locals": {"limit": 1}}'
OK_T = '{"id": "t", "action": "Transfer", "payload": {"amount": 50}, "locals": {"limit": 100}}'
HIGH = '{"id": "t", "action": "Transfer", "payload": {"amount": 50}, "locals": {"limit": 1}}'


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cli")
    policy = folder / "small.policy"
    policy.write_text(SMALL_CONFIRM)
    artifact = folder / "small.json"
    assert main(["compile", str(policy), "-o", str(artifact), "--k-max", "3",
                 "--objective", "Eventually(Confirm)"]) == OK
    return folder, policy, artifact


def run(capsys, *argv) -> tuple[int, str, str]:
    status = main([str(a) for a in argv])
    out = capsys.readouterr()
    return status, out.out, out.err


def test_compile_reports_what_it_built(built, capsys):
    folder, policy, _ = built
    status, out, _ = run(capsys, "compile", policy, "--no-explain")
    assert status == OK and "small.artifact.json" in out
    summary = json.loads(out[out.index("{"):])
    assert summary["explanations"] is None and summary["actions"] == ["Confirm", "Transfer"]


def test_check_accepts_rejects_and_explains(built, capsys):
    _, _, artifact = built
    # `Transfer` is declared but the formula never reads it, so S4 does not compute it.
    assert run(capsys, "check", artifact, OK_T)[:2] == (OK, "ACCEPT\n")
    assert run(capsys, "check", artifact, HIGH)[:2] == (OK, "ACCEPT [labels: Big]\n")
    status, out, _ = run(capsys, "check", artifact, BIG)
    assert status == REJECTED
    assert "REJECT_TEMPORAL at S5" in out and "With amount = 5000" in out

    status, out, _ = run(capsys, "check", artifact, BIG, "--json")
    data = json.loads(out)
    assert data["decision"] == "REJECT_TEMPORAL"
    assert data["feedback"]["blocking_values"]["values"][0]["register"] == "amount"

    status, out, _ = run(capsys, "check", artifact, BIG, "--no-explain")
    assert status == REJECTED and "Why:" not in out


def test_check_reads_the_reply_from_a_file_and_replays_history(built, capsys, tmp_path):
    _, _, artifact = built
    reply = tmp_path / "reply.json"
    reply.write_text(BIG)
    assert run(capsys, "check", artifact, reply)[0] == REJECTED
    history = tmp_path / "history.jsonl"
    history.write_text(OK_T + "\n")
    status, out, _ = run(capsys, "check", artifact, BIG, "--history", history)
    assert status == REJECTED and "E_REBIND_CONFLICT" in out     # amount is already 50
    history.write_text(BIG + "\n")
    status, _, err = run(capsys, "check", artifact, OK_T, "--history", history)
    assert status == ERROR and "history event 1 was rejected" in err


def test_require_uses_a_registered_objective(built, capsys):
    _, _, artifact = built
    assert run(capsys, "check", artifact, HIGH, "--require", "Eventually(Confirm)")[0] == OK
    status, _, err = run(capsys, "check", artifact, HIGH, "--require", "Eventually(Nope)")
    assert status == ERROR and "not registered" in err


def test_explain_never_commits(built, capsys, tmp_path):
    _, _, artifact = built
    status, out, _ = run(capsys, "explain", artifact, BIG)
    assert status == REJECTED and "Transfer is still possible now" in out
    assert run(capsys, "explain", artifact, OK_T)[0] == OK


def test_guide(built, capsys, tmp_path):
    _, _, artifact = built
    history = tmp_path / "h.json"
    history.write_text(HIGH)
    status, out, _ = run(capsys, "guide", artifact, "--slice", "t", "--history", history)
    assert status == OK and "## Still owed before this sequence may end\n- Confirm" in out
    status, out, _ = run(capsys, "guide", artifact, "--slice", "t", "--history", history,
                         "--action", "Confirm", "--json")
    assert status == OK and json.loads(out)["kind"] == "NOW"


def test_replay(built, capsys, tmp_path):
    _, _, artifact = built
    trace = tmp_path / "trace.json"
    trace.write_text(f"[{HIGH}]")
    status, out, _ = run(capsys, "replay", artifact, trace, "--end")
    assert status == REJECTED and "[1] t Transfer: ACCEPT" in out and "E_NOT_TERMINAL" in out
    trace.write_text(f'[{HIGH}, {{"id": "t", "action": "Confirm", "payload": {{"amount": 50}}}}]')
    status, out, _ = run(capsys, "replay", artifact, trace, "--end", "--json")
    rows = json.loads(out)
    assert status == OK and [r["decision"] for r in rows] == ["ACCEPT"] * 3


def test_info_task_and_graph(built, capsys):
    _, policy, artifact = built
    status, out, _ = run(capsys, "info", artifact)
    assert status == OK and json.loads(out)["formula_labels"] == ["Big", "Confirm"]
    status, out, _ = run(capsys, "task", artifact, "--no-schema")
    assert status == OK and "### Transfer" in out and "counts as `Big` when" in out
    from_artifact = run(capsys, "graph", artifact)
    from_policy = run(capsys, "graph", policy)
    assert from_artifact[0] == OK and from_artifact[1] == from_policy[1]
    assert run(capsys, "graph", artifact, "--dot")[1].startswith("digraph")


def test_errors_are_reported_not_raised(built, capsys, tmp_path):
    _, _, artifact = built
    other = tmp_path / "other.policy"
    other.write_text(SMALL_CONFIRM.replace("1000", "999"))
    status, _, err = run(capsys, "check", artifact, OK_T, "--source", other)
    assert status == ERROR and "E_ARTIFACT_MISMATCH" in err
    status, _, err = run(capsys, "check", tmp_path / "missing.json", OK_T)
    assert status == ERROR and "E_ARTIFACT_FORMAT" in err
    broken = tmp_path / "broken.policy"
    broken.write_text("policy {")
    status, _, err = run(capsys, "compile", broken)
    assert status == ERROR and "E_PARSE" in err


def test_python_dash_m_runs_the_cli(built):
    _, _, artifact = built
    out = subprocess.run([sys.executable, "-m", "src", "check", str(artifact), BIG],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == REJECTED and "REJECT_TEMPORAL" in out.stdout
