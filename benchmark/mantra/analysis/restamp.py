"""Re-key a compiled artifact to a policy source that differs from its own only in comments.

An artifact is matched to its policy by the hash of the exact source text, so a comment edit
(which the agent reads in a refusal's quoted declaration) would rebuild every table: about
3.5 hours for operations' travel policy. When the old and the new source parse and typecheck
to equal policies (spans included, so no declaration moved), the tables are the same, and the
artifact is saved again with the new source. Anything else is refused: rebuild instead.

    python -m benchmark.mantra.analysis.restamp <policy> <artifact>
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from src.artifact import bundle
from src.parser.parse import parse
from src.parser.typecheck import check


def restamp(policy: Path, artifact: Path) -> bool:
    new = policy.read_text()
    old = bundle.load(artifact)
    if old.source == new:
        print(f"{artifact}: already built from {policy}")
        return True
    if check(parse(old.source, str(policy))) != check(parse(new, str(policy))):
        print(f"{artifact}: the sources differ beyond comments; rebuild it")
        return False
    bundle.save(replace(old, source=new), artifact)
    bundle.load(artifact, source=new)                 # the key now matches
    print(f"{artifact}: re-keyed to {policy} (comments only)")
    return True


if __name__ == "__main__":
    sys.exit(0 if restamp(Path(sys.argv[1]), Path(sys.argv[2])) else 1)
