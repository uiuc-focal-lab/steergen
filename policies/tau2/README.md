# tau²-bench airline, retail and telecom: the domain policies as steergen policies

The domain policy each tau² agent is given in its system prompt
(`data/tau2/domains/airline/policy.md`, `data/tau2/domains/retail/policy.md`,
`data/tau2/domains/telecom/main_policy.md`) as steergen policies, one per kind of entity. Each rule quotes the line it encodes
(`policy.md:<line>`); rules with no line of their own are tagged `[derived]`.

| File | Sequence (slice) | Rules |
|---|---|---|
| `airline/airline_reservation.policy` | `<reservation_id>` | A3, A5 (bags added), A6–A10 |
| `airline/airline_user.policy` | `user:<user_id>` | A2, A5 (booking) |
| `retail/retail_session.policy` | `conversation` (one per simulation) | R1 (reading an order) |
| `retail/retail_user.policy` | `user:<user_id>` | R1, R2 (the profile, the default address) |
| `retail/retail_order.policy` | `order:<order_id>` | R1, R2, R3, R5–R11 |
| `telecom/telecom_customer.policy` | `cust:<customer_id>` (`record:<id>` for an id no identified customer owns) | T1, T8 (the user's line was shown) |
| `telecom/telecom_line.policy` | `line:<line_id>` | T4 (contract), T5, T6, T7, T8 (roaming, data) |
| `telecom/telecom_bill.policy` | `bill:<bill_id>` | T3, T4 (bills) |

Telecom is written as the airline policies and MANTRA sneaky-sasquatch's are: one policy per
entity (customer, line, bill), each with one id and one monitor (`benchmark/tau2/cross_policy.py`
checks they cannot conflict). Every fact reaches a policy as a result event; a line's facts that
no tool changes (its id, whether it is the user's line, its contract end date) are write-once
registers its details bind, and a bill's id is a register; roaming, data usage and a bill's
status change, so the rules on them are temporal over their results. `well_formed` holds only
conditions on a call's own values and the registers it reads (refuel's 2 GB, the user's line,
the contract), refused at S3b with the event's declaration, whose comments only define its
fields. The guard is MANTRA sneaky-sasquatch's (`TelecomGuard`: declarations, the monitor's
output as it is). Besides the earlier rules (T1 identify first, T3 payment request, T4 resume,
T5 refuel): T6 `[derived]` usage is read on the user's line (the line with the phone number the
user provided, tech_support_manual.md:153), T7 roaming is enabled on the user's line after it
was shown (main_policy.md:155, tech_support_manual.md:139), and T8 a transfer comes after the
user's line and its data usage were shown, not while its roaming is off or its data over the
limit unrefueled (main_policy.md:13-15, tech_support_manual.md:9, :117). The mapper keeps only where events go, the
registers each line's and bill's result bound (offered back to the calls that read them, as
airline's mapper does), and whether a line is the user's (its phone_number against the agent's
own get_customer_by_phone).

The rule names are the earlier tau² study's (`examples/tau2/*.policy` on
`codex/tau2-agentc-comparison`), so results can be compared rule by rule. The mappers are
`benchmark/tau2/airline.py`, `benchmark/tau2/retail.py` and `benchmark/tau2/telecom.py`; the guard is
`src.guard.PolicyGuard` (`benchmark/tau2/guard.py`); the runs and the report are
`benchmark/tau2/steer.py`; the offline checks are `benchmark/tau2/validate.py`.

Every policy declares its sequence id, as it declares its registers: `id : String` for each
of the ids above. The airline reservation's sequence holds two facts of its owner and of the
reservation that never change (policy.md:26, policy.md:127) as write-once registers: the
owner's membership, bound by the owner's profile, which the mapper relays (`user_shown`) to
every reservation the profile lists and to every reservation shown with that owner; and the
number of passengers, bound by the reservation's details. A call that reads them is refused
until both were shown. The details are read once in a sequence (A3): a second read shows
nothing new, so a refusal's paths never offer reading the reservation again; a change shows as
its own result (`flights_updated`, `reservation_cancelled`).

`send_certificate` names a user and an amount, not the reservation the certificate is for, so
the agent names it: every arm's agent is offered an optional `sequence_id` argument on that
tool (`env.EXTRA_ARGS`, removed before the call reaches tau²), and A10 is checked in that
reservation's sequence. With several reservations open and none named, the call is refused
with the open reservations listed.

## How the policies see a run

The setup is the one `src/guard.py` prescribes for every benchmark, and the one MANTRA's SOP
policies use (`policies/mantra/operation`):

- **Only what the agent was shown.** A mapper reads the agent's calls and the JSON the tools
  return to the agent, nothing else: never tau²'s database, a task's evaluation criteria,
  reference actions or the user simulator's instructions. A fact about a reservation, a line or
  a bill reaches a policy as a **result event** emitted from the tool result that showed it
  (`reservation_shown`, `line_shown`, `bill_shown`, ...). No rule forbids a result; the guard
  never refuses something that already happened.
- **Calls are events when a rule constrains them**, checked before they run; a call no rule
  constrains (the reads, searches, `get_flight_status`) is not an event, only its result is, as
  MANTRA's `check_inventory`. A refused call never reaches tau². A call that touches two
  entities (telecom `resume_line`: the customer's bills and the line's contract) is one event
  per policy and runs only if every policy accepts it.
- **Rules are mostly temporal**, over labels: "the last listing shows ..." is
  `(not Shown) S Label`, "was ever shown" is `O Label`, a forbidden call is `G(not Label)`; a
  temporal refusal (S4/S5) carries steergen's feedback with paths. A condition on a call's own
  arguments alone (a bag count is not negative) is its `well_formed`, and a call may read a
  register (`↑r`); those refusals come at S3 and name the condition or the value, and how to
  fix it, which is feedback too. Only labels of result events occur under a past operator: no
  rule looks back at a call, so a call `PolicyGuard` committed but `GuardedAgent` did not send
  (another call of the same message was refused) cannot change a later verdict.
- **Write-once registers hold the facts no tool can change**: a reservation's insurance
  (policy.md:124), booking time (policy.md:57) and whether a flight of it is dated before
  today (policy.md:141); a user's membership; a line's contract end date; whether a retail
  user is the conversation's customer, and whether an order is theirs. A later result offers the
  same value, so a register never conflicts; and because the explanation knows the value is
  fixed, a refusal that no completion can repair says so ("cancel_reservation can no longer
  happen in this sequence") instead of offering a path that needs a different value.
- **Dates** are read against each policy's own "The current time is ..." (airline policy.md:3,
  telecom main_policy.md:3): booking time as hours before it, a flight as having left if dated
  before that day, a contract end date as days after it. The policies compare the numbers.
- **Facts compared across events** (an update's flight list against the reservation's) are
  compared by the mapper with the last result the agent was shown for that entity; the policy
  states the rule over the resulting label.

## What the agent is told

Nothing but the monitors' own output (`PolicyGuard`): `api.render` of a refusal, with result
events named by the tool that shows them. A temporal refusal carries steergen's feedback: why,
the valid next actions now (one completable event per action and letter), and **where the
refused action can still go**: now (with other values), never, or after the events of up to
five accepted paths of minimal length (`explain.paths`; `k_max` 3, and 4 for the airline reservation policy, `guard.K_MAX`). For example, a resume of a
line whose bills were not checked:

```
## When resume_line can still happen (example sequences that would be accepted)
resume_line becomes possible after 1 other event(s) at the earliest (2 including it). For example:
1. a get_bills_for_customer result showing (unpaid_overdue=0) [labels: BillsClear, BillsShown] -> resume_line() [labels: Resume]
```

A refusal at S3b (a call's `well_formed` is false) names the false conjuncts with the values,
and also quotes the event's declaration from the policy source (`src.guard.event_declarations`):
its fields, the whole condition, and the comments in it that say what each field is and where
its value comes from (the call's own argument, or the reservation as last shown). A comment
inside a declaration is written for the agent; a comment before it (the policy.md quote) is
not shown. The airline guard leaves out the "Valid next actions now" section (`airline.OMIT`).

## Readings worth knowing

- **Retail, the customer** (R1, R2): the conversation's customer is the first user a lookup
  (`find_user_id_by_email`, `find_user_id_by_name_zip`) found (policy.md:14, "one user per
  conversation"). A profile is read and an address changed only for the customer, and an order
  is changed only once its result has shown it to be the customer's; for anyone else the
  refusal says the action "can no longer happen in this sequence". Reading an order needs a
  lookup first (the conversation's sequence, since whose an order is shows only in its
  details). Catalogue reads (products, items) are not gated: the catalogue is not the user's.
- **Retail, the status** (R3, R5–R11): a write needs the order's last shown status to be
  pending (cancel, modify) or delivered (return, exchange): "you should check its status before
  taking the action". Every write returns the order, so once an order was shown as pending
  (item modified), cancelled, return requested or exchange requested, no write to it can follow
  (policy.md:110, 84): the address and payment tools themselves accept any status containing
  "pending", so modifying an order after its items were modified is a violation the tools let
  through.

- **Flown** (A9, A6): a status result showed a flight of the reservation flying or landed,
  or a flight of it is dated before today and no status result showed a flight of it
  cancelled by the airline. A past-dated flight the airline cancelled was never flown, and
  "the flight is cancelled by airline" (policy.md:145) is itself a ground to cancel; once the
  agent has seen that status, the date no longer counts as flown (7 reservations in tau²'s
  database are cancellable only this way).
- **A2**: once the agent has looked a user up, it may change or cancel only a reservation
  whose owner (the `user_id` the reservation's own result shows) is a user it looked up. A
  reservation booked in the conversation is its user's, though the profile shown predates it.
- **T3, a bill shown not overdue** (main_policy.md:3, :105, :117): no tool makes a bill overdue
  and the time is fixed, so a bill once shown with another status is not overdue for the rest
  of the conversation. A payment request for it is refused as T3 always refused it, and the
  refusal says it can no longer happen, instead of a path through a result showing it overdue.
- **T8, the usage** (tech_support_manual.md:117, :9): T8's "not while its data is over the
  limit" can be decided only once the line's usage was shown, as its roaming is decided from
  its details; so a transfer also needs the usage shown.
- **T4, the bills** (main_policy.md:125, "all their overdue bills"): the agent has been shown
  the status of every bill of the customer (those its profile lists, and any other a result
  showed), and the last status of each is neither overdue nor awaiting payment.

## Not encoded, and why

- **Retail: explicit user confirmation** (policy.md:16), the cancellation reason the user gave
  (policy.md:90), the list of items the user confirmed (policy.md:120): what is said to the
  user is not in the trace. The two allowed reasons themselves are checked by the tool.
- **Retail: payment methods** (policy.md:102, 104, 114, 124, 134: a different single method, a
  gift card's balance, the refund to the original method or a gift card) and **items** (the
  same product, available): the tools check them. An item exchanged for the same item id is
  not checked by the exchange tool, and is refused here (R11).
- **Retail: reading another user's order** (policy.md:14): whose an order is shows only in the
  result of reading it, so the first read is not refused (any write to it is).

- **Explicit user confirmation** (airline policy.md:7) and every other rule about what is said
  to the user: there is no event for it in the trace.
- **The cancellation reason** (policy.md:139, 147): `cancel_reservation` takes no reason, so
  any insured reservation passes A9 (the sound direction).
- **The compensation amount** (policy.md:163, 165): the certificate is checked in the
  reservation the agent names, whose number of passengers its sequence holds, but the amount
  is not encoded.
- **Payment methods in the profile** (policy.md:80, 131), **seat availability**, **one bill
  awaiting payment** (main_policy.md:116), **a line must be active to suspend**: the tools
  check them.
- **Same-day departure.** A flight dated today has not left by date; it counts as flown only
  if `get_flight_status` showed it flying or landed.
- **A2 and a user looked up after the reservation.** Whether the reservation belongs to a
  user the agent looked up is decided when the reservation is shown.
- **One customer per conversation** (telecom). main_policy.md does not state it (retail's
  policy does, for users), so T1 accepts acting for any customer a lookup found. The earlier
  study's write-once `customer` register refused a second one.
