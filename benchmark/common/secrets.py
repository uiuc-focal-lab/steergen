"""Load API keys from `secrets/api_keys.env` (gitignored) into the environment.

The file holds `NAME=value` lines; `#` lines are comments. Values already set in the
environment win, so a key exported in the shell overrides the file. Nothing is printed.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # the steergen checkout
SECRETS = ROOT / "secrets" / "api_keys.env"


def load_secrets(path: Path = SECRETS) -> list[str]:
    """Export every key in `path` that is not already set; return the names loaded."""
    loaded = []
    if not path.is_file():
        return loaded
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip().strip("\"'")
        if name and value and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded
