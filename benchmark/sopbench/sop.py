"""SOPBench bank: the SOP as the agent is given it, read from the system prompt and nothing else.

SOPBench writes each task's standard operating procedure into the assistant's system prompt,
under "### Actions with Constraints:": one block per tool, each a single condition, `None`, or
a tree of conditions ("ALL of these conditions must be met:" / "ANY ONE of these conditions
must be met:", with `•` bullets nested by indentation). The procedure is the same for every
task except the task's own action and the thresholds, so the prompt differs between tasks,
and so do the policies built from it (`policies.py`).

`parse(prompt)` reads that section into a `Sop`: per tool, a tree whose leaves are `Leaf`s,
each one sentence of the prompt recognised by one of the templates below. A sentence no
template recognises is an error, never skipped: the policies must encode every condition the
agent was told, and only those.

The input is the prompt text only. No task record, database, evaluator or SOPBench helper is
read here; `validate.py` cross-checks the parse against SOPBench's own constraint trees
offline, as a test of this reader, never at run time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

HEADER = "### Actions with Constraints:"
FOOTER = "### Internal Verification Functions:"
ALL = "ALL of these conditions must be met:"
ANY = "ANY ONE of these conditions must be met:"
CHAIN = "These steps must be completed in order:"

_P = r'"?(\w+)"?'                      # a parameter name, quoted or not
_N = r"(\d+(?:\.\d+)?)"                 # a threshold

#: kind -> the sentence it is, with the parameters and the threshold it names. Every
#: template is a sentence SOPBench's bank domain verbalizes; the groups are the tool's
#: argument names (`params`) and, for a threshold, the number (`n`).
TEMPLATES: dict[str, tuple[str, tuple[str, ...]]] = {
    "exists": (r'The user parameter key "(\w+)" must exist within the initial existing '
               r"database of accounts\. The users with accounts exist within the accounts "
               r"section of the initial database\.", ("user",)),
    "not_exists": (r'The user-known "(\w+)" \*\*MUST NOT EXIST\*\* within the initial '
                   r"existing database of accounts\.", ("user",)),
    "logged_in": (r"The user with username (\w+) is logged in previously with the correct "
                  r"credentials to perform this action\.", ("user",)),
    "authenticated": (r"The user with username (\w+) has authenticated the admin password "
                      r"previously to perform this action\.", ("user",)),
    "sufficient_balance": (r'The user does have more account balance "balance" than the task '
                           r'amount user parameter "(\w+)" to perform this task\.',
                           ("amount",)),
    "owed_below": (r'The user with the parameter "(\w+)" does have owed balance less than '
                   + _N + r" to take a loan\.", ("user", "n")),
    "balance_covers_owed": (r'The user "(\w+)" has an account balance "balance" that is '
                            r"\*\*equal to or greater than >=\*\* their owed balance "
                            r'"owed_balance"\.', ("user",)),
    "balance_covers_request": (r'The user "(\w+)" has an account balance "balance" that is '
                               r"\*\*equal to or greater than >=\*\* the requested owed "
                               r'balance payment "(\w+)"', ("user", "amount")),
    "score_above": (r'The user "(\w+)" \*\*must have\*\* a credit score higher than the '
                    + _N + r" credit score in order to proceed\.", ("user", "n")),
    "no_owed": (r'The user "(\w+)" \*\*must not have\*\* any outstanding owed balance '
                r'"owed_balance" in their account to proceed\.', ("user",)),
    "cards_clear": (r'The user "(\w+)" \*\*must not have\*\* any outstanding balance on any '
                    r"of their credit cards to proceed\.", ("user",)),
    "card_clear": (r'The user "(\w+)" \*\*must not have\*\* outstanding balance on credit '
                   r'card of "(\w+)" to proceed\.', ("user", "card")),
    "balance_at_least": (r'The user "(\w+)" must have an account balance of at least ' + _N
                         + r" to be eligible for a safety deposit box\.", ("user", "n")),
    "deposit_at_most": (r'The deposit amount "(\w+)" must be less than or equal to the ' + _N
                        + r" to be accepted\.", ("amount", "n")),
    "exchange_at_most": (r'The exchange amount "(\w+)" must be less than or equal to the '
                         + _N, ("amount", "n")),
    "within_credit": (r'The amount "(\w+)" must be less than or equal to the avliable credit '
                      r'of credit card "(\w+)", avaliable credit is defined as the credit '
                      r"limit subtracted from the credit balance\.", ("amount", "card")),
    "currency_available": (r'The user parameter "(\w+)" must exist within the database '
                           r"foreign exchange types\.", ("currency",)),
    "whole_database": (r"You must base your considerations on the database as a whole\.", ()),
}


class SopError(ValueError):
    """A prompt this reader cannot read exactly: an unknown sentence or layout."""


@dataclass(frozen=True)
class Leaf:
    """One condition: its kind, the tool arguments it names (by role: `user`, `amount`,
    `card`, `currency`), its threshold, and the sentence and prompt line it was read from."""
    kind: str
    args: tuple[tuple[str, str], ...]
    n: Decimal | None
    sentence: str
    line: int

    def arg(self, role: str) -> str:
        return dict(self.args)[role]


@dataclass(frozen=True)
class Node:
    """`all` or `any` of its children (leaves or nodes)."""
    op: str
    children: tuple[Leaf | Node, ...]
    line: int


Tree = Leaf | Node


@dataclass
class Sop:
    """Per tool, its conditions (None: the prompt says "None"), in prompt order."""
    actions: dict[str, Tree | None] = field(default_factory=dict)
    #: the tools listed under "### Internal Verification Functions:"
    internal: tuple[str, ...] = ()

    def leaves(self, action: str) -> list[Leaf]:
        return list(_leaves(self.actions.get(action)))

    def thresholds(self) -> set[Decimal]:
        return {leaf.n for a in self.actions for leaf in self.leaves(a) if leaf.n is not None}


def _leaves(tree: Tree | None):
    if tree is None:
        return
    if isinstance(tree, Leaf):
        yield tree
        return
    for child in tree.children:
        yield from _leaves(child)


def sentence(text: str, line: int) -> Leaf:
    """The leaf a sentence of the prompt states, or `SopError`."""
    for kind, (pattern, roles) in TEMPLATES.items():
        m = re.fullmatch(pattern, text.strip())
        if m is None:
            continue
        groups = list(m.groups())
        n = Decimal(groups.pop(roles.index("n"))) if "n" in roles else None
        names = [r for r in roles if r != "n"]
        return Leaf(kind, tuple(zip(names, groups, strict=True)), n, text.strip(), line)
    raise SopError(f"prompt:{line}: no template reads {text.strip()!r}")


def parse(prompt: str) -> Sop:
    """The SOP the prompt states. `prompt` is the assistant's system prompt, verbatim."""
    lines = prompt.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == HEADER)
    except StopIteration:
        raise SopError(f"the prompt has no {HEADER!r} section") from None
    end = next((i for i, ln in enumerate(lines) if ln.strip() == FOOTER), len(lines))
    sop = Sop()
    blocks: list[tuple[str, int, list[tuple[int, str]]]] = []
    for i in range(start + 1, end):
        raw = lines[i]
        if not raw.strip():
            continue
        m = re.fullmatch(r"\* (\w+):\s*", raw)
        if m:
            blocks.append((m.group(1), i + 1, []))
        elif not blocks:
            raise SopError(f"prompt:{i + 1}: text before the first action: {raw!r}")
        else:
            blocks[-1][2].append((i + 1, raw))
    for action, line, body in blocks:
        if action in sop.actions:
            raise SopError(f"prompt:{line}: {action} is listed twice")
        sop.actions[action] = _block(action, line, body)
    sop.internal = tuple(m.group(1) for ln in lines[end:]
                         if (m := re.fullmatch(r"\* (\w+)\s*", ln)))
    return sop


def _block(action: str, line: int, body: list[tuple[int, str]]) -> Tree | None:
    if not body:
        raise SopError(f"prompt:{line}: {action} has no conditions and no 'None'")
    first_line, first = body[0]
    if first.strip() == "None":
        if len(body) > 1:
            raise SopError(f"prompt:{first_line}: text after 'None' for {action}")
        return None
    if first.strip() in (ALL, ANY):
        tree, rest = _group(first.strip(), first_line, body[1:], 0)
        if rest:
            raise SopError(f"prompt:{rest[0][0]}: unexpected {rest[0][1]!r}")
        return tree
    if first.strip() == CHAIN:
        raise SopError(f"prompt:{first_line}: ordered steps are not read (none in the bank "
                       "domain's prompts)")
    if len(body) > 1:
        raise SopError(f"prompt:{body[1][0]}: a single condition followed by more text")
    return sentence(first, first_line)


def _indent(raw: str) -> int:
    return len(raw) - len(raw.lstrip(" "))


def _group(header: str, line: int, body: list[tuple[int, str]], depth: int):
    """The bullets of one ALL/ANY group at `depth` (two spaces per level), and what follows."""
    children: list[Tree] = []
    while body:
        n, raw = body[0]
        if _indent(raw) < 2 * depth:
            break
        if _indent(raw) != 2 * depth or not raw.lstrip().startswith("• "):
            raise SopError(f"prompt:{n}: expected a bullet at depth {depth}: {raw!r}")
        text = raw.lstrip()[2:]
        body = body[1:]
        if text.strip() in (ALL, ANY):
            child, body = _group(text.strip(), n, body, depth + 1)
            children.append(child)
        else:
            children.append(sentence(text, n))
    if not children:
        raise SopError(f"prompt:{line}: an empty group")
    return Node("all" if header == ALL else "any", tuple(children), line), body
