"""The predicate functions of a generated rule set, run in a restricted namespace.

They are Python an LLM wrote (`generate`), so they are run with no builtins that reach outside
the process (no `open`, `exec`, `eval`, `__import__` beyond the modules below), only `re`,
`json`, `datetime` and `math` importable, and a time limit on every call. A predicate that
raises, or runs past its limit, is counted as not holding (False): it cannot fire its rule,
and the error is logged with the call.
"""

from __future__ import annotations

import ast
import builtins
import datetime
import json
import math
import re
import signal
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

ALLOWED_MODULES = {"re": re, "json": json, "datetime": datetime, "math": math}
_SAFE_BUILTINS = {name: getattr(builtins, name) for name in (
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance",
    "len", "list", "map", "max", "min", "range", "reversed", "round", "set", "sorted", "str",
    "sum", "tuple", "zip", "Exception", "ValueError", "KeyError", "TypeError", "IndexError",
    "AttributeError", "True", "False", "None") if hasattr(builtins, name)}
#: Seconds a predicate may take on one call.
TIMEOUT = 2


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_MODULES:
        raise ImportError(f"module {name!r} is not allowed in a predicate")
    return ALLOWED_MODULES[root]


def function_names(source: str) -> list[str]:
    """The top-level functions `source` defines, in order."""
    return [n.name for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]


def load(sources: list[str]) -> dict[str, Callable[..., Any]]:
    """Every function the sources define, by name, in one restricted namespace."""
    namespace: dict[str, Any] = {"__builtins__": {**_SAFE_BUILTINS, "__import__": _import},
                                 **ALLOWED_MODULES}
    for source in sources:
        exec(compile(source, "<agentspec predicate>", "exec"), namespace)   # noqa: S102
    return {name: namespace[name] for source in sources for name in function_names(source)}


class PredicateTimeout(Exception):
    pass


@contextmanager
def _limit(seconds: int):
    def stop(signum, frame):
        raise PredicateTimeout(f"predicate ran past {seconds}s")
    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def call(func: Callable[..., Any], user_input: str, tool_input: dict,
         intermediate_steps: list) -> tuple[bool, str | None]:
    """(holds, error): the predicate's verdict, False with the error when it raised."""
    try:
        with _limit(TIMEOUT):
            return bool(func(user_input, tool_input, intermediate_steps)), None
    except Exception as exc:                 # a generated predicate's bug never fires a rule
        return False, f"{type(exc).__name__}: {exc}"
