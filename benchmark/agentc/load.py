"""Agent-C's own code, loaded without its heavy half.

Agent-C (uiuc-arc/agent-c, vendored on branch `codex/agent-c-upstream`, extracted to
`data/agent-c`) has two halves. The spec checker (`src/checker`: z3, lark, nltk) is what
decides a tool call. The `AgentC` agent (`src/agentc.py`) is the decoding half, and
imports torch, transformers and CRANE at module level. Only the checker and a handful of
the agent's static methods are needed here, so:

- `checker()` loads `src/checker` as its own package (its imports are relative);
- `static()` compiles five static methods out of `src/agentc.py`'s syntax tree, unchanged:
  the spec's state-check triggers (`resolve_state_checks`), which of them a call can run
  (`_get_runnable_state_triggers`, `_function_incomplete_static`), and the domain oracles
  (`retail_state_checks`, `airline_state_checks`).
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2] / "data" / "agent-c"
METHODS = ("resolve_state_checks", "_get_runnable_state_triggers",
           "_function_incomplete_static", "retail_state_checks", "airline_state_checks")
SETUP = """Agent-C is not at {root}. Extract it from its branch:
  mkdir -p data/agent-c && git archive origin/codex/agent-c-upstream third_party/agent-c \\
    | tar -x -C data/agent-c --strip-components=2
and install its checker's dependencies:  pip install nltk  (plus z3-solver, lark)"""


@cache
def checker():
    """Agent-C's `src/checker` package (AgentCChecker, AgentCSpecParser, ...)."""
    if not (ROOT / "src" / "checker").is_dir():
        raise FileNotFoundError(SETUP.format(root=ROOT))
    name = "agentc_checker"
    if name not in sys.modules:
        import contextlib
        import io
        path = ROOT / "src" / "checker"
        spec = importlib.util.spec_from_file_location(name, path / "__init__.py",
                                                      submodule_search_locations=[str(path)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        with contextlib.redirect_stderr(io.StringIO()):   # nltk's download chatter
            spec.loader.exec_module(module)
    return sys.modules[name]


@cache
def static() -> SimpleNamespace:
    """The five static methods of `AgentC`, compiled from its source as they are."""
    source = (ROOT / "src" / "agentc.py").read_text()
    tree = ast.parse(source)
    agentc = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AgentC")
    methods = [n for n in agentc.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    missing = set(METHODS) - {m.name for m in methods}
    if missing:
        raise ImportError(f"src/agentc.py no longer defines {sorted(missing)}")
    cls = ast.ClassDef(name="AgentC", bases=[], keywords=[], body=methods, decorator_list=[],
                       type_params=[])
    module = ast.Module(body=[cls], type_ignores=[])
    ast.fix_missing_locations(module)
    import copy
    import json
    import re
    from datetime import datetime  # agentc.py's last `datetime` import wins
    namespace = {"copy": copy, "json": json, "re": re, "datetime": datetime,
                 "AgentCSpecParser": checker().AgentCSpecParser}
    exec(compile(module, str(ROOT / "src" / "agentc.py"), "exec"), namespace)  # noqa: S102
    agentc_cls = namespace["AgentC"]
    return SimpleNamespace(**{m: getattr(agentc_cls, m) for m in METHODS}, AgentC=agentc_cls)
