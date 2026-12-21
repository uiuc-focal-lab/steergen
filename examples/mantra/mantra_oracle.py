"""Score traces with MANTRA's own evaluator. Run inside a MANTRA checkout, not steergen.

MANTRA's package is also called `src`, so it cannot be imported next to steergen's; `check.py`
runs this file in a child process with the checkout as its working directory:

    cd <MANTRA> && python <this file> IN.json OUT.json

IN.json maps a case directory to a list of traces, each a list of `[tool_name, args]`.
OUT.json maps the same directory to one list per trace: each check's pass/fail, in order.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from pydantic import TypeAdapter  # noqa: E402
from src.mantra.checks.ast_nodes import Check  # noqa: E402
from src.mantra.checks.evaluator import evaluate_trace  # noqa: E402


def main(source: str, target: str) -> None:
    requests = json.loads(Path(source).read_text())
    adapter = TypeAdapter(list[Check])
    out = {}
    for case_dir, traces in requests.items():
        data = json.loads((Path(case_dir) / "test_case.json").read_text())
        checks = adapter.validate_python(data["checks"])
        out[case_dir] = [
            [r.passed for r in evaluate_trace(checks, [(t, a) for t, a in trace]).results]
            for trace in traces
        ]
    Path(target).write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
