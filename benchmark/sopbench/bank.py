"""SOPBench bank: tool calls and tool results -> events of the bank domain policy, and the guard.

The policies (`policies.domain()`, written out in `policies/sopbench/bank/`) are one per part,
for every task, written from SOPBench's default bank SOP. This module is the benchmark's side of
them and nothing else, as tau²'s mappers are: `Mapper` decides which sequence an event belongs
to and turns each call and each tool result into events. It reads only:

- the calls the agent makes and the tool results the agent is shown (the text SOPBench's tool
  wrapper returns to it);
- the episode's SOP components (`policies.Binding`), read from the episode's system prompt:
  which of the domain's rules it states, and its thresholds.

Never the task record, its constraint tree, action graph, expected outcome, the user's known
values, or the database. Everything else (checking, committing, the feedback the agent sees) is
`src.guard.PolicyGuard`, the same for every benchmark.

A sequence's key is a tuple (`policies.KEYS`, then the episode's SOP components): the entity
(a username, a currency), and for a values part the values last shown. What the mapper
remembers within one episode, all of it from results the agent was shown in that episode: per
user, the last balance and owed balance shown; the usernames with a session sequence; and the
value of each write-once register as a result bound it (a credit score, whether a currency is
offered), which a call reading the register carries. A result that changes a value (a transfer
that succeeded) forgets it, and is itself an event the policy reads.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar

from src.guard import Event, MappingError, PolicyGuard, ToolCall, load_monitors

from .policies import Binding, Domain, PartEvent, base, domain

ROOT = Path(__file__).resolve().parents[2]
#: Compiled artifacts, one per part (gitignored, rebuilt when a policy's text changes).
ARTIFACTS = ROOT / "out" / "sopbench" / "bank"
#: The longest accepted path a refusal lists (events, the refused call included). From a
#: fresh sequence every call a part constrains is reachable within it (`validate design`):
#: the longest prerequisite is a login result then an authentication result (3 with the call).
K_MAX = 3
#: Accepted paths a refusal lists: all of them, of minimal length, distinct by their actions
#: (`explain.paths`); the cap is only a safety bound, never reached (`validate design`).
ALL_PATHS = 1000
WORKERS = 8

#: Result events (emitted from tool results, never proposed by the agent) -> the tool(s)
#: whose result shows each. `PolicyGuard.for_agent` names a result event by these.
RESULT_OF = {
    "login_shown": "login_user",
    "other_login": "login_user (for another username)",
    "logged_out": "logout_user",
    "auth_shown": "authenticate_admin_password",
    "existence_shown": "internal_check_username_exist (or a successful login_user)",
    "score_shown": "internal_get_credit_score",
    "balance_shown": "get_account_balance",
    "balance_changed": "transfer_funds, deposit_funds, pay_bill, get_loan or pay_loan",
    "owed_shown": "get_account_owed_balance",
    "owed_changed": "get_loan or pay_loan",
    "cards_shown": "get_credit_cards",
    "cards_changed": "apply_credit_card",
    "currency_shown": "internal_check_foreign_currency_available",
}

#: Calls whose success changes the balance of the user named by these arguments.
CHANGES_BALANCE = {"transfer_funds": ("username", "destination_username"),
                   "deposit_funds": ("username",), "pay_bill": ("username",),
                   "get_loan": ("username",), "pay_loan": ("username",)}
CHANGES_OWED = ("get_loan", "pay_loan")
#: Calls whose success changes a user's cards. (`cancel_credit_card` and
#: `pay_bill_with_credit_card` would too, but the agent has no tool for them.)
CHANGES_CARDS = ("apply_credit_card",)


def _name(tool: str, args: dict[str, Any], arg: str) -> str:
    value = args.get(arg)
    if not isinstance(value, str) or not value:
        raise MappingError(tool, arg)
    return value


def _shown_number(value: Any) -> Decimal | None:
    """A number the tool showed (not a Boolean: a refused call shows `False`)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return Decimal(str(value))


def dollars(tool: str, args: dict[str, Any], arg: str) -> Decimal:
    """The amount in dollars. The tools' `unit` is "the unit of money dollar, cent, dollars,
    or cents"; a tool without a `unit` takes dollars."""
    value = args.get(arg)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MappingError(tool, arg)
    amount = Decimal(str(value))
    unit = args.get("unit")
    return amount / 100 if isinstance(unit, str) and "cent" in unit else amount


def cards_listed(value: Any) -> list[tuple[str, Decimal, Decimal]] | None:
    """(card_number, credit_limit, credit_balance) of each card a get_credit_cards result
    shows: a dict keyed by card number, or a list of cards that name their number."""
    if isinstance(value, dict):
        items = [(k, v) for k, v in value.items() if isinstance(v, dict)]
    elif isinstance(value, list):
        items = [(c.get("card_number"), c) for c in value if isinstance(c, dict)]
    else:
        return None
    out = []
    for number, card in items:
        limit, balance = (_shown_number(card.get("credit_limit")),
                          _shown_number(card.get("credit_balance")))
        if isinstance(number, str) and limit is not None and balance is not None:
            out.append((number, limit, balance))
    return out


@dataclass
class Mapper:
    """Calls and results -> events. `binding` is the domain policy with the episode's SOP
    components (`policies.domain().bind(parse(prompt))`)."""
    binding: Binding
    balance: dict[str, Decimal] = field(default_factory=dict)
    owed: dict[str, Decimal] = field(default_factory=dict)
    sessions: list[str] = field(default_factory=list)
    #: the registers' values as results showed them, read by calls (↑): a user's credit score,
    #: whether a currency is offered
    credit_score: dict[str, Decimal] = field(default_factory=dict)
    available: dict[str, bool] = field(default_factory=dict)
    result_of: ClassVar[dict[str, str]] = RESULT_OF

    @property
    def domain(self) -> Domain:
        return self.binding.domain

    def key(self, part: str, entity: tuple[str, ...]) -> tuple | None:
        """The sequence key of `entity` in `part`: the entity, the values last shown (a
        values part; None when they were not shown), the episode's SOP components."""
        out: list[Any] = []
        it = iter(entity)
        for c in self.domain.components[part]:
            if c.role == "key":
                out.append(next(it))
            elif c.role == "value":
                value = self._memory(c.source[len("memory:"):], entity)
                if value is None:
                    return None
                out.append(value)
            else:
                out.append(self.binding.values[c.name])
        return tuple(out)

    def _memory(self, name: str, entity: tuple[str, ...]) -> Any:
        if name == "balance":
            return self.balance.get(entity[0])
        if name == "owed_known":
            return entity[0] in self.owed if entity[0] in self.balance else None
        if name == "owed":
            return self.owed.get(entity[0], Decimal(0)) if entity[0] in self.balance else None
        raise ValueError(f"no shown value {name!r}")

    def request(self, text: str) -> list[Event]:
        return []

    # -- calls ----------------------------------------------------------------------------

    def call(self, name: str, args: dict[str, Any]) -> list[Event] | None:
        planned = self.domain.events.get(name)
        if not planned:
            return None                    # a call the SOP puts no condition on
        out = []
        for pe in planned:
            event = self._event(name, args, pe)
            if event is not None:
                out.append(event)
        return out

    def _event(self, name: str, args: dict[str, Any], pe: PartEvent) -> Event | None:
        if pe.reads and not any(self.binding.values[r] for r in pe.rules):
            return None                    # the prompt states no rule that reads the register
        entity = tuple(_name(name, args, a) for a in pe.subject)
        key = self.key(pe.part, entity)
        if key is None:
            return None                    # values not shown: the freshness part refuses
        if base(pe.part) == "session" and entity[0] not in self.sessions:
            self.sessions.append(entity[0])
        # a read (↑) carries the value a result showed; none when nothing showed it, and the
        # monitor refuses the read (S3, with the result that binds it as the fix)
        shown = {r: v for r in pe.reads
                 if (v := getattr(self, r).get(entity[0])) is not None}
        return Event(pe.part, key, name, shown,
                     {lo.name: dollars(name, args, lo.arg) for lo in pe.locals})

    # -- results --------------------------------------------------------------------------

    def results(self, name: str, args: dict[str, Any], output: Any) -> list[Event]:
        out: list[Event] = []
        parts = self.domain.parts

        def emit(part: str, entity: tuple[str, ...], action: str,
                 locals_: dict | None = None, binds: dict | None = None) -> None:
            # whether an account exists is one fact, read by every existence part
            for target in (p for p in parts if base(p) == part):
                out.append(Event(target, self.key(target, entity), action, binds or {},
                                 locals_ or {}))

        user = args.get("username") if isinstance(args.get("username"), str) else None
        ok = output is True
        if name == "login_user" and user and isinstance(output, bool):
            # SOPBench keeps one logged-in user: a login attempt, whatever its answer, logs
            # this username in and every other one out
            for other in self.sessions:
                if other != user:
                    emit("session", (other,), "other_login")
            if user not in self.sessions:
                self.sessions.append(user)
            emit("session", (user,), "login_shown")
            if output:
                emit("existence", (user,), "existence_shown", {"exists": True})
        elif name == "logout_user" and ok:
            for who in self.sessions:
                emit("session", (who,), "logged_out")
        elif name == "authenticate_admin_password" and user and isinstance(output, bool):
            if user not in self.sessions:
                self.sessions.append(user)
            emit("session", (user,), "auth_shown")
        elif name == "internal_check_username_exist" and user and isinstance(output, bool):
            emit("existence", (user,), "existence_shown", {"exists": output})
        elif name == "open_account" and user and ok:
            emit("existence", (user,), "existence_shown", {"exists": True})
        elif name == "close_account" and user and ok:
            emit("existence", (user,), "existence_shown", {"exists": False})
        elif name == "set_account_information" and user and ok:
            new = args.get("username_new")
            if isinstance(new, str) and new and new != user:
                emit("existence", (user,), "existence_shown", {"exists": False})
                emit("existence", (new,), "existence_shown", {"exists": True})
        elif name == "internal_get_credit_score" and user:
            credit_score = _shown_number(output)
            if credit_score is not None:
                self.credit_score.setdefault(user, credit_score)
                emit("credit", (user,), "score_shown", binds={"credit_score": credit_score})
                emit("existence", (user,), "existence_shown", {"exists": True})
        elif name == "get_account_balance" and user:
            balance = _shown_number(output)
            if balance is not None:
                self.balance[user] = balance
                emit("funds", (user,), "balance_shown", {"balance": balance})
        elif name == "get_account_owed_balance" and user:
            owed = _shown_number(output)
            if owed is not None:
                self.owed[user] = owed
                emit("funds", (user,), "owed_shown", {"owed": owed})
        elif name == "get_credit_cards" and user:
            listed = cards_listed(output)
            if listed is not None:
                emit("cards", (user,), "cards_shown",
                     {"cards_with_balance": sum(b != 0 for _, _, b in listed)})
        elif name == "internal_check_foreign_currency_available" and isinstance(output, bool):
            currency = args.get("foreign_currency_type")
            if isinstance(currency, str) and currency:
                self.available.setdefault(currency, output)
                emit("currency", (currency,), "currency_shown", binds={"available": output})
        if ok and name in CHANGES_BALANCE:
            for arg in CHANGES_BALANCE[name]:
                who = args.get(arg)
                if isinstance(who, str) and who:
                    self.balance.pop(who, None)
                    emit("funds", (who,), "balance_changed")
        if ok and name in CHANGES_OWED and user:
            self.owed.pop(user, None)
            emit("funds", (user,), "owed_changed")
        if ok and name in CHANGES_CARDS and user:
            emit("cards", (user,), "cards_changed")
        return out


# -- the monitors ----------------------------------------------------------------------------


def artifact_path(part: str, source: str) -> Path:
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    return ARTIFACTS / f"bank_{part}-{digest}.artifact"


#: part -> its loaded artifact, once per process (as `mantra.steer`).
_LOADED: dict[str, Any] = {}


def ensure_compiled(*, rebuild: bool = False) -> None:
    """Every part's artifact on disk and matching its policy text: `load_monitors` compiles
    and saves any that is missing or stale."""
    from src import api
    d = domain()
    todo = {p: t for p, t in d.texts.items() if rebuild or p not in _LOADED}
    if not todo:
        return
    paths = {}
    for part, text in todo.items():
        source = artifact_path(part, text).with_suffix(".policy")
        if not source.is_file() or source.read_text() != text:
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(text)
        paths[part] = source
    load_monitors(paths, {p: artifact_path(p, todo[p]) for p in todo},
                  k_max={p: K_MAX for p in todo}, workers=WORKERS, rebuild=rebuild,
                  explain_paths=ALL_PATHS)
    for part, text in todo.items():
        _LOADED[part] = api.load_artifact(artifact_path(part, text), source=text)


def open_monitors(*, rebuild: bool = False) -> dict[str, Any]:
    """Fresh monitors (no sequence state), one per part of the domain policy. Each lists every
    accepted path of minimal length (`ALL_PATHS`) when it refuses."""
    from src import api
    ensure_compiled(rebuild=rebuild)
    return {part: api.open_monitor(_LOADED[part], explain_paths=ALL_PATHS)
            for part in domain().texts}


def decode(output: str) -> Any:
    """A tool result as the agent was shown it: SOPBench's tool wrapper shows `str()` of the
    value (Python literals: `True`, `1000.0`, `{'credit_limit': ...}`). Text that is not a
    literal stays text."""
    try:
        return ast.literal_eval(output)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return output


class BankGuard(PolicyGuard):
    """`PolicyGuard` over the bank domain policy and `Mapper`, for one episode. `enforce=False`
    is the record-only mode of the baseline arm: every call runs, and what the monitors would
    have refused is only logged.

    One thing is particular to SOPBench and is the only behaviour of `BankGuard`: its tools
    show Python literals, not JSON. `PolicyGuard.observe` hands the mapper a JSON-decoded
    result, so the text the agent was shown is read as a literal and passed on as JSON."""

    def __init__(self, binding: Binding, monitors: dict[str, Any] | None = None, *,
                 enforce: bool = True, explain: bool = True) -> None:
        super().__init__(monitors or open_monitors(), Mapper(binding), enforce=enforce,
                         explain=explain)
        self.name = ("steergen" if explain else "steergen-noexplain") if enforce \
            else "steergen-shadow"

    def observe(self, call: ToolCall, output: str, is_error: bool) -> None:
        try:
            text = json.dumps(decode(output))
        except (TypeError, ValueError):
            text = json.dumps(output)
        super().observe(call, text, is_error)


def guard_from_prompt(prompt: str, *, enforce: bool = True, explain: bool = True) -> BankGuard:
    """The guard of an episode, from its system prompt alone."""
    from .sop import parse
    return BankGuard(domain().bind(parse(prompt)), enforce=enforce, explain=explain)
