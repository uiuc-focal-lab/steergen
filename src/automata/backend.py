"""Temporal backend protocol and the symbol coding both backends share.

Policy propositions are CamelCase identifiers; `ltlf2dfa`'s parser accepts only lowercase
names, and Spot would need quoting. Rather than trusting either tool's identifier rules,
every proposition is mangled to `p0`, `p1`, ... on the way out and mapped back on the way
in, so a proposition name can never be reinterpreted as operator syntax.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..parser.fragment import Fragment
from .symbolic_dfa import SymbolicDFA


class BackendUnavailable(RuntimeError):
    """The backend's external tool is not installed. Never a policy error."""


class TranslationError(RuntimeError):
    """The backend produced something that failed import or validation."""


@dataclass(frozen=True)
class AlphabetCoding:
    """A bijection between policy proposition names and backend-safe symbols."""

    forward: tuple[tuple[str, str], ...]

    @classmethod
    def of(cls, propositions: frozenset[str]) -> AlphabetCoding:
        return cls(tuple((name, f"p{i}") for i, name in enumerate(sorted(propositions))))

    @property
    def encode(self) -> dict[str, str]:
        return dict(self.forward)

    @property
    def decode(self) -> dict[str, str]:
        return {symbol: name for name, symbol in self.forward}


@runtime_checkable
class TemporalCompiler(Protocol):
    name: str
    capability: frozenset[Fragment]

    def available(self) -> bool:
        """Whether the external tool is importable, checked before compiling."""

    def compile(self, formula, propositions: frozenset[str]) -> SymbolicDFA:
        ...


@dataclass(frozen=True)
class BackendStatus:
    """Whether a temporal backend's external tool is installed, and what it covers."""

    name: str
    available: bool
    covers: str
    remedy: str

    def __str__(self) -> str:
        mark = "ok" if self.available else "MISSING"
        return f"{self.name}: {mark} ({self.covers})"


def backend_status() -> tuple[BackendStatus, ...]:
    """Report which backends are usable.

    Imported lazily so this module stays free of the adapters that import it. Used by the
    test session to warn when a missing tool would silently reduce coverage rather than
    fail anything.
    """
    from .ltlf2dfa_backend import Ltlf2DfaBackend
    from .spot_backend import SpotBackend

    return (
        BackendStatus(
            name="spot",
            available=SpotBackend().available(),
            covers=("tests only: an independent translation of future-only formulas, and "
                    "the legacy route (route=\"legacy\")"),
            remedy="conda install -c conda-forge spot",
        ),
        BackendStatus(
            name="mona",
            available=Ltlf2DfaBackend(past=True).available(),
            covers=("every policy, with every operator (X, F, G, U, Y, O, S, mixed "
                    "nesting): ltlf2dfa translates the formula and MONA builds the automaton "
                    "(M13)"),
            remedy=("build MONA from github.com/cs-au-dk/MONA into the environment "
                    "(./configure --prefix=$CONDA_PREFIX && make && make install); "
                    "it is packaged for neither Homebrew nor conda-forge"),
        ),
    )


def missing_backends() -> tuple[BackendStatus, ...]:
    return tuple(status for status in backend_status() if not status.available)
