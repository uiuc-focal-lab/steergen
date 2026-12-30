"""`python -m src ...` runs the command line (`src/cli.py`)."""

import sys

from .cli import main

sys.exit(main())
