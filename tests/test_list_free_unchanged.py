"""M14's separate channel: a policy with no list persistent variable is untouched.

The artifact (automaton, tables, explanations, policy view) and the task block of every
shipped example and 30 generated policies must hash exactly as they did before M14
(`golden/list_free.json`, recorded by `golden_list_free.py`).

The hashes are recomputed with each policy in a fresh process of its own, as they were
recorded: earlier Z3 work in the same process can change how an equivalent table formula is
printed (this was already so before M14), and the promise is about what a compile
produces, not about the state a process is in."""

from __future__ import annotations

import json
import subprocess
import sys

from tests.golden_list_free import FIXTURE, ROOT, cases

RECORDED = json.loads(FIXTURE.read_text())


def test_the_fixture_covers_every_case():
    assert sorted(RECORDED) == sorted(name for name, *_ in cases())


def test_artifact_and_task_block_are_unchanged():
    out = subprocess.run([sys.executable, "-m", "tests.golden_list_free"],
                         capture_output=True, text=True, cwd=ROOT, check=True).stdout
    now = json.loads(out)
    changed = sorted(name for name in RECORDED if now.get(name) != RECORDED[name])
    assert changed == []


def test_a_list_free_policy_never_loads_the_list_channel():
    probe = """
import sys
from src.artifact.build import build
from src.api import open_monitor
source = open("examples/open_close.policy").read()
open_monitor(build(source, explain=False))
print(sorted(m for m in sys.modules
             if m.startswith("src.") and ".list_" in m))
"""
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         cwd=ROOT, check=True).stdout.strip()
    assert out == "[]"
