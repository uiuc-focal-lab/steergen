"""Mixed past/future formulas, compiled exactly through first-order logic and MONA (M12).

LTLf with past is a notation for first-order logic over a finite word: every operator,
past or future, is a quantifier over positions relative to the one it is evaluated at. So
the whole formula — a past operator around a future one included — translates to one FO
sentence evaluated at position 0, and MONA turns that sentence into a minimal DFA. No
abstraction and no product: nothing is split off, so nothing needs the pure-past property
the product construction (`product.py`) relies on.

    fo(p, x)        = x ∈ P
    fo(X φ, x)      = ∃y. y = x+1 ∧ y ≤ max ∧ fo(φ, y)             (strong next)
    fo(Y φ, x)      = ∃y. y+1 = x ∧ fo(φ, y)                        (false at 0)
    fo(F φ, x)      = ∃y. x ≤ y ≤ max ∧ fo(φ, y)
    fo(G φ, x)      = ∀y. x ≤ y ≤ max → fo(φ, y)
    fo(O φ, x)      = ∃y. y ≤ x ∧ fo(φ, y)
    fo(φ U ψ, x)    = ∃y. x ≤ y ≤ max ∧ fo(ψ, y) ∧ ∀z. x ≤ z < y → fo(φ, z)
    fo(φ S ψ, x)    = ∃y. y ≤ x ∧ fo(ψ, y) ∧ ∀z. y < z ≤ x → fo(φ, z)

This is `semantics.satisfies_at` clause for clause, which is the argument for exactness;
the validation every compiled automaton passes is the check. The cost is MONA's: each
quantifier alternation may exponentiate, so a deeply mixed formula can be large or slow.
A run past `TIMEOUT_S` is reported as a `TranslationError`, never as a wrong automaton.

The program header, MONA's flags and the output parse are `ltlf2dfa`'s, which the pure-past
backend already depends on and which that backend's validation already exercises.
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
from itertools import count

from ..parser import ast as A
from ..parser.fragment import Fragment
from .backend import AlphabetCoding, BackendUnavailable, TranslationError
from .ltlf2dfa_backend import parse_mona_dot
from .symbolic_dfa import SymbolicDFA

TIMEOUT_S = 60
_HEADER = "var2 $ where ~ex1 p where true: p notin $ & p+1 in $;\nallpos $;"


def to_fol(formula: A.TFormula, encode: dict[str, str]) -> str:
    """The MONA sentence saying `formula` holds at position 0."""
    fresh = (f"t{i}" for i in count())

    def fo(node: A.TFormula, x: str) -> str:
        if isinstance(node, A.TTrue):
            return "true"
        if isinstance(node, A.TFalse):
            return "false"
        if isinstance(node, A.TEnd):
            return f"({x} in {encode['End'].upper()})"
        if isinstance(node, A.TProp):
            return f"({x} in {encode[node.name].upper()})"
        if isinstance(node, A.TUnary):
            op, inner = node.op, node.operand
            if op == "not":
                return f"~{fo(inner, x)}"
            y = next(fresh)
            if op == "X":
                return f"(ex1 {y}: {y} in $ & {y} = {x}+1 & {y} <= max($) & {fo(inner, y)})"
            if op == "Y":
                return f"(ex1 {y}: {y} in $ & {y}+1 = {x} & {fo(inner, y)})"
            if op == "F":
                return f"(ex1 {y}: {y} in $ & {x} <= {y} & {y} <= max($) & {fo(inner, y)})"
            if op == "G":
                return f"(all1 {y}: ({y} in $ & {x} <= {y} & {y} <= max($)) => {fo(inner, y)})"
            if op == "O":
                return f"(ex1 {y}: {y} in $ & {y} <= {x} & {fo(inner, y)})"
            raise TranslationError(f"unhandled unary operator {op!r}")
        if isinstance(node, A.TBinary):
            op = node.op
            if op in ("and", "or", "implies"):
                symbol = {"and": "&", "or": "|", "implies": "=>"}[op]
                return f"({fo(node.left, x)} {symbol} {fo(node.right, x)})"
            y, z = next(fresh), next(fresh)
            if op == "U":
                return (f"(ex1 {y}: {y} in $ & {x} <= {y} & {y} <= max($) & "
                        f"{fo(node.right, y)} & "
                        f"(all1 {z}: ({z} in $ & {x} <= {z} & {z} < {y}) => "
                        f"{fo(node.left, z)}))")
            if op == "S":
                return (f"(ex1 {y}: {y} in $ & {y} <= {x} & {fo(node.right, y)} & "
                        f"(all1 {z}: ({z} in $ & {y} < {z} & {z} <= {x}) => "
                        f"{fo(node.left, z)}))")
            raise TranslationError(f"unhandled binary operator {op!r}")
        raise AssertionError(f"unhandled formula {node!r}")

    return fo(formula, "0")


def mona_program(formula: A.TFormula, coding: AlphabetCoding) -> str:
    variables = sorted(symbol.upper() for _, symbol in coding.forward)
    declared = f"var2 {', '.join(variables)};\n" if variables else ""
    return f"{_HEADER}\n{declared}{to_fol(formula, coding.encode)};\n"


def run_mona(program: str, timeout_s: float = TIMEOUT_S) -> str:
    """MONA's DFA listing for `program`, in a private directory (MONA reads a file)."""
    with tempfile.TemporaryDirectory(prefix="steergen-mona-") as tmp:
        path = os.path.join(tmp, "formula.mona")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(program)
        process = subprocess.Popen(["mona", "-q", "-u", "-w", path], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            output, errors = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise TranslationError(
                f"MONA did not finish within {timeout_s:g} s; the mixed formula is too "
                "large for the exact construction") from None
    if process.returncode != 0 or "error" in errors.lower():
        raise TranslationError(f"MONA failed: {(errors or output).strip()[:500]}")
    return output


class FolBackend:
    """Every temporal formula, mixed nesting included, as one FO sentence for MONA."""

    name = "mona-fol"
    capability = frozenset(Fragment)

    def available(self) -> bool:
        import shutil

        try:
            import ltlf2dfa  # noqa: F401
        except ImportError:
            return False
        return shutil.which("mona") is not None

    def compile(self, formula: A.TFormula, propositions: frozenset[str]) -> SymbolicDFA:
        if not self.available():
            raise BackendUnavailable(
                "mixed past/future formulas need MONA on PATH (and ltlf2dfa for its output "
                "parser); build MONA from github.com/cs-au-dk/MONA")
        from ltlf2dfa.ltlf2dfa import output2dot

        coding = AlphabetCoding.of(propositions)
        dot = output2dot(run_mona(mona_program(formula, coding)))
        return parse_mona_dot(dot, propositions, coding.decode)
