"""SOPBench bank: the domain's SOP as steergen policies, one per part, for every task.

**One policy for the domain.** SOPBench gives the agent its bank SOP in the system prompt,
under "### Actions with Constraints:". The default SOP (SOPBench's "full" default constraints)
is `policies/sopbench/bank/default_prompt.txt`, the prompt of 34 of the 134 tasks verbatim.
Every other task's prompt is that SOP with one difference: for the task's own action it states
a *subset* of the default conditions, and its thresholds may differ (`validate parse` checks
this for every task). The policies are written once, from the default SOP (`domain()`), and
compiled once.

**What an episode's prompt changes is data, not policy.** For each rule ("this action needs
this condition") the episode's prompt either states it or does not, and each threshold has the
value the prompt gives. These are facts of the conversation that no tool can change, known
before any event, so they are part of each sequence's key (a tuple id, read as `id[i]`, as the
tau² airline policy keeps a reservation's passengers and its owner's membership), and a rule
applies when its key component says the prompt states it. `Domain.bind(parse(prompt))` reads
them from the episode's prompt and nothing else; a prompt that states a condition the domain
policy has no rule for is refused (`SopError`).

**How a condition is read.** The prompt's "Core Operating Principles" say: "Validate all
required conditions in the specified order before proceeding with the target action. Use the
most relevant tools to verify each prerequisite condition. Proceed with the target action only
when all conditions are met." So a condition is a fact the agent must have been *shown by a
tool result before the call*, and the last such result must show it holding:

    G(Action_rule implies <the condition, "the last result about it shows it holds">)

A condition on the call's own arguments (a deposit or exchange limit) needs no result.

**Comparing a call with what a result showed** ("the balance covers the amount") is split in
two, so that the comparison is the policy's and every refusal has paths:

- a *freshness* part (`funds`, `card`), keyed by the account or card, states that the value
  was shown since it last changed: `(not BalanceChanged) S BalanceShown`. Before it is shown,
  this part refuses the call, with the paths that show it;
- a *values* part (`funds_values`, `card_values`), keyed by the account or card *and the values
  last shown* (`id[1]` is the balance shown), compares them with the call's arguments:
  `transfer_funds` is accepted only `when id[1] >= amount_in_dollars`. The mapper puts a call
  into a values sequence only when those values were shown (otherwise the freshness part has
  already refused it). The key is fixed, so an explanation never offers another balance, and
  a refusal says what amounts the shown balance allows.

Parts and their sequence keys (then the episode's SOP components):

| part | key | facts |
|---|---|---|
| `session` | `(user)` | login and authentication attempts, logout |
| `existence`, `existence_<arg>` | `(name)` | whether the account the argument names exists |
| `credit` | `(user)` | the credit score |
| `funds` | `(user)` | balance and owed balance were shown since they last changed |
| `funds_values` | `(user, balance, owed_known, owed)` | the balance and owed balance last shown |
| `cards` | `(user)` | every card's balance (the card list) |
| `card` | `(user, card)` | one card was shown since it last changed |
| `card_values` | `(user, card, credit_limit, credit_balance)` | that card as last shown |
| `currency` | `(currency)` | whether the bank offers the currency |

A conjunction splits across parts (a call is accepted only if every part that sees it accepts
it). A disjunction may span parts only when every part but one reads the same formula for each
of its disjuncts, so the split is exact (`pay_loan`'s: `funds` reads "the balance was shown" for
both, `funds_values` the two comparisons). Only labels of result events occur under a past
operator: no rule looks back at a call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from functools import cache
from pathlib import Path

from .sop import Leaf, Node, Sop, SopError, Tree, parse

ROOT = Path(__file__).resolve().parents[2]
#: SOPBench's default bank SOP, verbatim: the prompt of every task whose own action has the
#: default conditions and thresholds (`validate parse`).
DEFAULT_PROMPT = ROOT / "policies" / "sopbench" / "bank" / "default_prompt.txt"
QUOTE_FILE = "default_prompt.txt"
#: The tools the agent is given, as SOPBench describes them (the same in every task:
#: `audit policies`).
TOOLS = ROOT / "policies" / "sopbench" / "bank" / "tools.json"


@cache
def offered() -> frozenset[str]:
    import json
    return frozenset(t["name"] for t in json.loads(TOOLS.read_text()))

PARTS = ("session", "existence", "credit", "funds", "funds_values", "cards", "card",
         "card_values", "currency", "exchange")

#: Each part's sequence key (before the SOP components): (name, sort, where it comes from).
#: `arg:<role>` is the call's argument for that role, `memory:<field>` the value last shown.
KEYS = {
    "session": [("user", "String", "arg:user")],
    "existence": [("name", "String", "arg:user")],
    "credit": [("user", "String", "arg:user")],
    "funds": [("user", "String", "arg:user")],
    "funds_values": [("user", "String", "arg:user"), ("balance", "Real", "memory:balance"),
                     ("owed_known", "Bool", "memory:owed_known"),
                     ("owed", "Real", "memory:owed")],
    "cards": [("user", "String", "arg:user")],
    "card": [("user", "String", "arg:user"), ("card", "String", "arg:card")],
    "card_values": [("user", "String", "arg:user"), ("card", "String", "arg:card"),
                    ("credit_limit", "Real", "memory:credit_limit"),
                    ("credit_balance", "Real", "memory:credit_balance")],
    "currency": [("currency", "String", "arg:currency")],
    "exchange": [("currency", "String", "arg:currency")],
}
#: Write-once registers: the facts no tool can change (as the tau² airline policy keeps a
#: reservation's insurance and its owner's membership). A result binds one (↓); a call whose
#: rule reads it reads it (↑), and is refused at S3, with the fix, while nothing bound it.
#: A call is an event of such a part only when the episode's prompt states a rule of the part
#: for it (`PartEvent.rules`): an unconditional read would require the fact where the prompt
#: does not.
REGISTERS = {"credit": [("credit_score", "Real")], "currency": [("available", "Bool")]}
#: The argument a role names when a condition names none (an argument limit, a sentence
#: that names no user): the call's own.
DEFAULT_ARG = {"user": "username", "card": "card_number", "currency": "foreign_currency_type"}
#: `whole_database` ("You must base your considerations on the database as a whole") is not
#: encoded: no tool the agent is given shows the database.
NOT_ENCODED = {"whole_database"}

#: Result events per part (`bank.RESULT_OF` names the tool that shows each).
RESULTS = {
    "session": """\
  // Result: login_user answered for this username, either way (tools.json: "Returns true or
  // false for login success or failure."). [derived] SOPBench's scorer counts a login
  // attempt as logging the user in, whatever the credentials (its state tracker); so does
  // this policy.
  event login_shown[]()
    well_formed true
  eventLabel LoginShown[] matches login_shown when true

  // Result: login_user answered for another username. [derived] SOPBench keeps one
  // logged-in user, so this one is no longer logged in.
  event other_login[]()
    well_formed true
  eventLabel OtherLogin[] matches other_login when true

  // Result: logout_user answered true, for any username (tools.json: "Logs out the user by
  // forgetting all user-said information.").
  event logged_out[]()
    well_formed true
  eventLabel LoggedOut[] matches logged_out when true

  // Result: authenticate_admin_password answered for this username, either way. [derived]
  // As for a login, SOPBench's scorer counts the attempt.
  event auth_shown[]()
    well_formed true
  eventLabel AuthShown[] matches auth_shown when true
""",
    "existence": """\
  // Result: whether an account with this username exists: internal_check_username_exist's
  // answer (tools.json: "Returns true or false if some username does exist within the
  // database."). [derived] Also a login_user or internal_get_credit_score that succeeded for
  // it (it exists); an open_account that succeeded (it exists now), a close_account that
  // succeeded (it does not), a set_account_information that renamed it (the old name does
  // not, the new one does).
  event existence_shown[](local exists : Bool)
    well_formed true
  eventLabel ExistShown[] matches existence_shown when true
  eventLabel Exists[]     matches existence_shown when exists
  eventLabel Absent[]     matches existence_shown when not exists
""",
    "credit": """\
  // tools.json: internal_get_credit_score "Gets the credit score of a user." No tool changes
  // it.
  register credit_score : Real

  // Result: internal_get_credit_score's answer for this username. It binds the score: the
  // calls whose rules read it read it (↑credit_score, refused until the score was shown).
  event score_shown[↓credit_score]()
    well_formed true
""",
    "funds": """\
  // Result: get_account_balance's answer for this username.
  event balance_shown[](local balance : Real)
    well_formed true
  eventLabel BalanceShown[] matches balance_shown when true

  // Result: a call that changes this account's balance succeeded (transfer_funds from or to
  // it, deposit_funds, pay_bill, get_loan, pay_loan): the balance shown before is out of date.
  event balance_changed[]()
    well_formed true
  eventLabel BalanceChanged[] matches balance_changed when true

  // Result: get_account_owed_balance's answer for this username.
  event owed_shown[](local owed : Real)
    well_formed true
  eventLabel OwedShown[] matches owed_shown when true
  eventLabel OwedZero[]  matches owed_shown when owed == 0

  // Result: a call that changes the owed balance succeeded (get_loan, pay_loan).
  event owed_changed[]()
    well_formed true
  eventLabel OwedChanged[] matches owed_changed when true
""",
    "funds_values": "",
    "cards": """\
  // Result: get_credit_cards's list for this username: how many of the cards it lists have
  // an outstanding balance.
  event cards_shown[](local cards_with_balance : Int)
    well_formed true
  eventLabel CardsShown[] matches cards_shown when true
  eventLabel CardsClear[] matches cards_shown when cards_with_balance == 0

  // Result: a call that changes this user's cards succeeded (apply_credit_card; the agent
  // has no tool for cancel_credit_card or pay_bill_with_credit_card).
  event cards_changed[]()
    well_formed true
  eventLabel CardsChanged[] matches cards_changed when true
""",
    "card": """\
  // Result: this card's credit balance, from get_credit_card_info or a get_credit_cards list
  // that shows it.
  event card_shown[](local credit_balance : Real)
    well_formed true
  eventLabel CardShown[] matches card_shown when true
  eventLabel CardClear[] matches card_shown when credit_balance == 0

  // Result: a call that changes this card succeeded (pay_bill_with_credit_card,
  // cancel_credit_card).
  event card_changed[]()
    well_formed true
  eventLabel CardChanged[] matches card_changed when true
""",
    "card_values": "",
    "currency": """\
  // tools.json: internal_check_foreign_currency_available "Returns true or false if the
  // foreign currency type is available at this bank." No tool changes it.
  register available : Bool

  // Result: internal_check_foreign_currency_available's answer for this currency. It binds
  // whether the bank offers it: an exchange reads it (↑available, refused until it was
  // shown).
  event currency_shown[↓available]()
    well_formed true
""",
    "exchange": "",
}

LOGGED_IN = "((not (LoggedOut[] or OtherLogin[])) S LoginShown[])"
AUTHENTICATED = f"((not LoggedOut[]) S (AuthShown[] and {LOGGED_IN}))"
BALANCE_KNOWN = "((not BalanceChanged[]) S BalanceShown[])"
CARD_KNOWN = "((not CardChanged[]) S CardShown[])"


def camel(name: str) -> str:
    return "".join(p[:1].upper() + p[1:] for p in name.split("_") if p)


def base(part: str) -> str:
    return "existence" if part.startswith("existence") else part


def order(part: str) -> tuple[int, str]:
    return (PARTS.index(base(part)), part)


def existence_part(arg: str) -> str:
    """Existence is checked per argument naming an account: `existence` for `username`,
    `existence_<arg>` for another (`destination_username`)."""
    return "existence" if arg == "username" else f"existence_{arg}"


def role_arg(leaf: Leaf, role: str) -> str:
    return dict(leaf.args).get(role, DEFAULT_ARG[role])


# -- the rules of the default SOP ------------------------------------------------------------


def conjuncts(tree: Tree | None) -> list[Tree]:
    if tree is None:
        return []
    if isinstance(tree, Node) and tree.op == "all":
        return [c for child in tree.children for c in conjuncts(child)]
    return [tree]


def leaves(tree: Tree) -> list[Leaf]:
    if isinstance(tree, Leaf):
        return [tree]
    return [leaf for c in tree.children for leaf in leaves(c)]


def shape(tree: Tree):
    """A conjunct's identity, thresholds aside: what an episode's prompt is matched on."""
    if isinstance(tree, Leaf):
        return (tree.kind, tree.args)
    return (tree.op, frozenset(shape(c) for c in tree.children))


def slug(tree: Tree) -> str:
    if isinstance(tree, Leaf):
        args = [v for r, v in tree.args if r != "amount" and v != DEFAULT_ARG.get(r)]
        return "_".join([tree.kind, *args])
    return "_or_".join(slug(c) for c in tree.children)


@dataclass(frozen=True)
class Component:
    """One component of a part's sequence key: `role` is `key` (from the call's arguments),
    `value` (the value last shown), `rule` (whether the episode's prompt states the rule) or
    `threshold` (the threshold the episode's prompt gives the rule)."""
    name: str
    sort: str
    role: str
    source: str


@dataclass(frozen=True)
class Local:
    """A local of a call's event: the amount argument `arg`, in dollars."""
    name: str
    arg: str


@dataclass(frozen=True)
class PartEvent:
    """An action's event in one part: the arguments keying its sequence, its locals, the
    registers it reads (↑), and the rules of the part it is constrained by. An event that
    reads a register exists in an episode only when its prompt states one of those rules."""
    part: str
    subject: tuple[str, ...]
    locals: tuple[Local, ...]
    reads: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()


@dataclass
class _Part:
    components: list[Component] = field(default_factory=list)
    result_labels: list[str] = field(default_factory=list)
    calls: dict[str, dict] = field(default_factory=dict)   # action -> locals, labels, subject
    rules: list[tuple[str, str]] = field(default_factory=list)

    def component(self, c: Component) -> int:
        for i, have in enumerate(self.components):
            if have.name == c.name:
                return i
        self.components.append(c)
        return len(self.components) - 1


@dataclass
class Domain:
    """The domain policy: per part its text and key layout; per action its events; per rule
    (action, shape) its key component, and its threshold components."""
    texts: dict[str, str] = field(default_factory=dict)
    components: dict[str, list[Component]] = field(default_factory=dict)
    events: dict[str, list[PartEvent]] = field(default_factory=dict)
    rules: dict[tuple[str, object], str] = field(default_factory=dict)
    thresholds: dict[str, dict[str, str]] = field(default_factory=dict)
    #: actions the prompt states rules for but the agent has no tool for
    not_offered: list[str] = field(default_factory=list)

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(sorted(self.texts, key=order))

    def bind(self, sop: Sop) -> Binding:
        """The episode's SOP components, read from its prompt's SOP: which rules the prompt
        states, and their thresholds. A prompt stating what the domain has no rule for is
        refused."""
        values: dict[str, object] = {}
        for name in self.rules.values():
            values[name] = False
            for t in self.thresholds.get(name, {}).values():
                values[t] = Decimal(0)
        known = {a for a, _ in self.rules}
        for action, tree in sop.actions.items():
            if action not in offered():
                continue                   # no tool: a call to it can never run
            for c in conjuncts(tree):
                if all(leaf.kind in NOT_ENCODED for leaf in leaves(c)):
                    continue
                name = self.rules.get((action, shape(c)))
                if name is None:
                    raise SopError(f"prompt:{c.line}: {action} has a condition the domain "
                                   f"policy has no rule for: {slug(c)}"
                                   + ("" if action in known else " (an unknown action)"))
                values[name] = True
                for leaf in leaves(c):
                    if leaf.n is not None:
                        values[self.thresholds[name][leaf.kind]] = leaf.n
        return Binding(self, values)


@dataclass(frozen=True)
class Binding:
    """The domain policy and one episode's SOP components (component name -> value)."""
    domain: Domain
    values: dict[str, object]


def _contributions(leaf: Leaf, action: str, rule: str, parts: dict[str, _Part]) -> dict:
    """What one condition asks of each part (part -> formula), declaring the labels, locals
    and key components it needs."""
    a = camel(action)
    k = leaf.kind

    def part(name: str) -> _Part:
        p = parts.setdefault(name, _Part())
        if not p.components:
            p.components = [Component(key, sort, "value" if src.startswith("memory:")
                                      else "key", src) for key, sort, src in KEYS[base(name)]]
        return p

    def call(name: str, subject: tuple[str, ...] | None = None) -> dict:
        p = part(name)
        default = tuple(DEFAULT_ARG[src[4:]] for _, _, src in KEYS[base(name)]
                        if src.startswith("arg:"))
        c = p.calls.setdefault(action, {"locals": {}, "labels": {}, "subject": default,
                                        "reads": [], "rules": []})
        if subject is not None:
            c["subject"] = subject
        return c

    def threshold(name: str) -> int:
        return part(name).component(Component(f"{rule}_n", "Real", "threshold", rule))

    def dollars(name: str, arg: str) -> str:
        local = f"{arg}_in_dollars"
        call(name)["locals"][local] = Local(local, arg)
        return local

    if k == "logged_in":
        call("session")
        return {"session": LOGGED_IN}
    if k == "authenticated":
        call("session")
        return {"session": AUTHENTICATED}
    if k in ("exists", "not_exists"):
        arg = role_arg(leaf, "user")
        name = existence_part(arg)
        call(name, (arg,))
        return {name: "((not ExistShown[]) S Exists[])" if k == "exists"
                else "((not ExistShown[]) S Absent[])"}
    if k == "score_above":
        call("credit")["reads"] = ["credit_score"]
        i = threshold("credit")
        label = f"{a}_credit_score_above_threshold"
        call("credit")["labels"][label] = f"credit_score > id[{i}]"
        return {"credit": f"{label}[↑credit_score]"}
    if k in ("owed_below", "balance_at_least"):
        call("funds")
        i = threshold("funds")
        if k == "owed_below":
            label, event, cond = f"OwedBelow_{a}", "owed_shown", f"owed < id[{i}]"
            last = "OwedShown[] or OwedChanged[]"
        else:
            label, event, cond = f"BalanceAtLeast_{a}", "balance_shown", f"balance >= id[{i}]"
            last = "BalanceShown[] or BalanceChanged[]"
        part("funds").result_labels.append(f"  eventLabel {label}[] matches {event} when {cond}")
        return {"funds": f"((not ({last})) S {label}[])"}
    if k == "no_owed":
        call("funds")
        return {"funds": "((not (OwedShown[] or OwedChanged[])) S OwedZero[])"}
    if k in ("sufficient_balance", "balance_covers_request", "balance_covers_owed"):
        call("funds")
        call("funds_values")
        if k == "balance_covers_owed":
            label, cond = f"{a}_balance_covers_owed", "id[2] and id[1] >= id[3]"
        else:
            local = dollars("funds_values", leaf.arg("amount"))
            label, cond = f"{a}_balance_covers_{leaf.arg('amount')}", f"id[1] >= {local}"
        call("funds_values")["labels"][label] = cond
        return {"funds": BALANCE_KNOWN, "funds_values": f"{label}[]"}
    if k in ("deposit_at_most", "exchange_at_most"):
        name = "funds" if k == "deposit_at_most" else "exchange"
        local = dollars(name, leaf.arg("amount"))
        i = threshold(name)
        label = f"{a}_{leaf.arg('amount')}_at_most_limit"
        call(name)["labels"][label] = f"{local} <= id[{i}]"
        return {name: f"{label}[]"}
    if k == "cards_clear":
        call("cards")
        return {"cards": "((not (CardsShown[] or CardsChanged[])) S CardsClear[])"}
    if k == "card_clear":
        call("card")
        return {"card": "((not (CardShown[] or CardChanged[])) S CardClear[])"}
    if k == "within_credit":
        call("card")
        local = dollars("card_values", leaf.arg("amount"))
        label = f"{a}_{leaf.arg('amount')}_within_credit"
        call("card_values")["labels"][label] = f"{local} <= id[2] - id[3]"
        return {"card": CARD_KNOWN, "card_values": f"{label}[]"}
    if k == "currency_available":
        call("currency")["reads"] = ["available"]
        label = f"{a}_currency_shown_offered"
        call("currency")["labels"][label] = "available"
        return {"currency": f"{label}[↑available]"}
    raise SopError(f"{action}: no reading for {k}")


def ports(call: dict) -> str:
    """A call's ports: the registers it reads."""
    return ", ".join(f"↑{r}" for r in call["reads"])


def _conjunct(tree: Tree, action: str, rule: str, parts: dict[str, _Part]) -> dict[str, str]:
    if isinstance(tree, Leaf):
        return _contributions(tree, action, rule, parts)
    if tree.op != "any":
        raise SopError(f"{action}: a nested ALL group")
    each = [_conjunct(c, action, rule, parts) for c in tree.children]
    names = sorted({p for e in each for p in e}, key=order)
    varying = [p for p in names if len({e.get(p, "true") for e in each}) > 1]
    if len(varying) > 1:
        raise SopError(f"{action}: a disjunction whose split over {varying} is not exact")
    return {p: (each[0][p] if p not in varying else
                "(" + " or ".join(e.get(p, "true") for e in each) + ")") for p in names}


def build(sop: Sop) -> Domain:
    """The domain policy of an SOP (the default one: `domain()`)."""
    parts: dict[str, _Part] = {}
    out = Domain()
    number = 0
    for action, tree in sop.actions.items():
        if action not in offered():
            out.not_offered.append(action)
            continue
        for c in conjuncts(tree):
            if all(leaf.kind in NOT_ENCODED for leaf in leaves(c)):
                continue
            number += 1
            rule = f"{action}__{slug(c)}"
            out.rules[(action, shape(c))] = rule
            out.thresholds[rule] = {leaf.kind: f"{rule}_n" for leaf in leaves(c)
                                    if leaf.n is not None}
            touched = _conjunct(c, action, rule, parts)
            quotes = "\n".join(f'  //   {QUOTE_FILE}:{leaf.line}  "{_clip(leaf.sentence)}"'
                               for leaf in leaves(c))
            for name, formula in touched.items():
                p = parts[name]
                i = p.component(Component(rule, "Bool", "rule", rule))
                gate = f"{camel(action)}_{slug(c)}"
                if gate in p.calls[action]["labels"]:
                    raise SopError(f"{name}: the label {gate} names both a rule's gate and a "
                                   "condition")
                p.calls[action]["labels"] = {gate: f"id[{i}]", **p.calls[action]["labels"]}
                p.calls[action]["rules"].append(rule)
                gate = f"{gate}[{ports(p.calls[action])}]"
                p.rules.append((f"  // B{number} [policy] {action}: "
                                f"{slug(c).replace('_or_', ' or ')}\n{quotes}",
                                f"G({gate} implies {formula})"))
    for name in sorted(parts, key=order):
        p = parts[name]
        out.texts[name] = _text(name, p)
        out.components[name] = list(p.components)
        for action, c in p.calls.items():
            out.events.setdefault(action, []).append(
                PartEvent(name, c["subject"], tuple(c["locals"].values()), tuple(c["reads"]),
                          tuple(c["rules"])))
    return out


@cache
def domain() -> Domain:
    """The bank domain policy, from SOPBench's default SOP (`DEFAULT_PROMPT`)."""
    return build(parse(DEFAULT_PROMPT.read_text()))


# -- text ------------------------------------------------------------------------------------


def _clip(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence)


KEY_NOTES = {
    "session": "the username",
    "existence": "the username the call names",
    "credit": "the username",
    "funds": "the username",
    "funds_values": "the username, the balance last shown, whether an owed balance was\n"
                    "// shown since it last changed, and that owed balance",
    "cards": "the username",
    "card": "the username and the card number",
    "card_values": "the username, the card number, and the card's credit limit and\n"
                   "// credit balance last shown",
    "currency": "the currency",
    "exchange": "the currency",
}
ROLE_NOTES = {"key": "from the call's arguments", "value": "the value last shown",
              "rule": "the episode's prompt states this rule",
              "threshold": "the threshold the episode's prompt gives it"}


def _text(part: str, p: _Part) -> str:
    name = f"SOPBenchBank{camel(part)}"
    arg = part[len("existence_"):] if part.startswith("existence_") else ""
    keyed = f"the account the call's {arg} names" if arg else KEY_NOTES[base(part)]
    comps = ",\n        ".join(f"{c.name} : {c.sort}" for c in p.components)
    index = "\n".join(f"  //   id[{i}] {c.name}: {ROLE_NOTES[c.role]}"
                      for i, c in enumerate(p.components))
    formula = "\n\n".join(f"{comment}\n  {'' if i == 0 else 'and '}{f}"
                           for i, (comment, f) in enumerate(p.rules))
    read = set(re.findall(r"(\w+)\[[^\]]*\]", "\n".join(f for _, f in p.rules)))

    def used(line: str) -> bool:
        """Only labels the formula reads are declared (no `W_UNUSED_LABEL`)."""
        m = re.match(r"\s*eventLabel (\w+)\[", line)
        return m is None or m.group(1) in read

    rule = "  // " + "=" * 84
    body = [
        f"// SOPBench bank, part `{part}`: one of the domain's policies, the same for every task;",
        "// policies/sopbench/README.md explains the sequences, the events and the tags.",
        "// Written from the agent's system prompt (SOPBench's default bank SOP,",
        f"// policies/sopbench/bank/{QUOTE_FILE}, quoted below as \"{QUOTE_FILE}:<line>\") and",
        "// the tool descriptions (policies/sopbench/bank/tools.json) only, by",
        "// benchmark/sopbench/policies.py. No task, expected outcome, action graph, database or",
        "// score was read, and no username, card, currency, amount or threshold appears: they",
        "// are key components and locals, filled at run time from the agent's calls, the tool",
        "// results it is shown, and its own system prompt.",
        f"// Sequence: {keyed}; then the episode's SOP, read from its",
        "// system prompt: whether it states each rule below, and its thresholds. These are",
        "// facts of the conversation no tool can change, so an explanation never offers another",
        "// value for them.",
        "// Rules B<n> are numbered in the order of the SOP; each states one condition of the",
        "// prompt [policy], under the reading of policies/sopbench/README.md.",
        f"policy {name} {{",
        f"  id : ({comps})",
        index]
    results = [ln for ln in RESULTS[base(part)].rstrip("\n").splitlines() if used(ln)]
    if results:
        body += ["", rule, "  // Results: what a tool result showed the agent", rule, "",
                 *results]
    if p.result_labels:
        body += ["", "  // The rules' thresholds, as labels of the results that show the value.",
                 *p.result_labels]
    body += ["", rule, "  // Calls the SOP puts conditions on (any other call is not an event:",
             "  // no rule of this part constrains it; its result may be)", rule]
    for action, c in p.calls.items():
        params = ", ".join(f"local {lo.name} : Real" for lo in c["locals"].values())
        body += ["", f"  event {action}[{ports(c)}]({params})", "    well_formed true"]
        for label, when in c["labels"].items():
            body.append(f"  eventLabel {label}[{ports(c)}] matches {action} when {when}")
    body += ["", "  formula", formula, "}"]
    return "\n".join(body) + "\n"


def main() -> None:
    """`python -m benchmark.sopbench.policies [OUTDIR]`: write the domain policies, one
    `bank_<part>.policy` per part (default: next to the default prompt)."""
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PROMPT.parent
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("bank_*.policy"):
        old.unlink()
    for part, text in domain().texts.items():
        (out / f"bank_{part}.policy").write_text(text)
        print(out / f"bank_{part}.policy")


if __name__ == "__main__":
    main()
