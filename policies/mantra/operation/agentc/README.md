# MANTRA operations in Agent-C's specification language

The three operations policies (`../operations_{hardware,software,travel}.policy`) translated
into Agent-C's spec language (`data/agent-c/src/checker/grammars.py`), for the Agent-C
baseline (`benchmark/mantra/agentc.py`). Each block in a `.agentc` file names the steergen
rule it encodes. Lines starting with `//` are comments; the loader strips them because
Agent-C's grammar has no comments.

| File | Steergen policy | Rules encoded | Not expressible |
|---|---|---|---|
| `operations_hardware.agentc` | `operations_hardware.policy` | H1–H5, H8, H9, the order join | H6 |
| `operations_software.agentc` | `operations_software.policy` | S1–S4 (S2 tier 3 approximated) | – |
| `operations_travel.agentc` | `operations_travel.policy` | T1–T15 except T5b (T4 in part) | T5b |

## What Agent-C sees

Agent-C checks a proposed call against the trace of calls that ran: each call's name, its
arguments and its output. Each output is the tool's JSON as a string. A spec can read three
kinds of input:

- **arguments**, bound to variables (`create_purchase_order(item_id=i, priority=p)`);
- **an event's own output**, via `f:event(...)` and `output(f)`, with `contains`. A
  constraint can only read the output of its own event, never another event's;
- **database lookups** at the time of the proposed call. These are `str_from_state(...)`
  etc., which Agent-C evaluates with a per-domain oracle (for tau-bench,
  `retail_state_checks` / `airline_state_checks` in `src/agentc.py`). Ours is
  `operations_state_checks` in `benchmark/mantra/agentc.py`, written the same way. It has
  four lookups: `item_status` and `item_lead_time` (hardware inventory); `rail_mandatory`
  and `short_na_flight` (the travel data, computed as `check_distance` computes them).

The user's request is the first event of every trace, `user_request(text)`, as in the
steergen policies (`operation.py`'s mapper feeds it the same way). It is not a tool: the
model never sees it.

## Where the translation differs from the steergen policies

Agent-C's language has `before`, `after`, `forall`, `exists`, `sequence` (and
`just_*`), `~`, `&&` and `||`. It has no "since", no "last occurrence", no numbers read out
of strings, and no regular expressions on arguments (`regex_match` builds its pattern over
a fresh variable, not over the argument). So:

| Rule | Steergen | Agent-C |
|---|---|---|
| H1–H4 | the **last** inventory listing for the item (`(not Inventory) S InStock`) | the item's status and lead time **in the database** at the time of the call, plus "an inventory check happened before". Agent-C's database lookups are its way of reading such facts. |
| H2/H3 | "high priority" by a case-insensitive regex | `contains` with nine spellings |
| H3 | Standard PO: one of three branches per order | `before(..portal..) \|\| before(..user_request..)`: one branch for **all** standard POs of the trace. This is Agent-C's own idiom (its retail spec writes `before(..) \|\| before(..)` the same way). |
| H6 | an item listed above $2,000, once ordered, needs signed delivery | **not expressible**. The price is a number inside a past event's output, and a database lookup reads only the proposed call's own arguments. An obligation triggered by a past order cannot read its price. |
| H8 | "residential" by a case-insensitive regex | `contains` with three spellings |
| S2 tier 3 | three verification ids | a non-empty list (Agent-C turns lists into strings and cannot count their items) |
| S3/S4 | SSC target by regex (`SSC`, or `SSC` then a separator) | starts with `SSC` / `ssc` / `Ssc` |
| S3 | the **last** scan passed | **some** earlier scan of the software passed (scores are fixed per software, so the two agree) |
| T2/T3 | the `check_distance` result (`RailMandatory`, `ShortNAFlight`) | the same facts as database lookups on the booking's origin and destination |
| T4 | no rebooking after confirmed, over-budget, **or downgraded to a Warning** | confirmed or over-budget only. The downgrade is a `flag_policy_violation` output, which names a booking id, not a route. |
| T5b | a booking over the per-diem that stands as a Warning owes a waiver | **not expressible**. It needs two past events (the booking's arguments and the flag's output) linked by a booking id that only appears in outputs. |
| T7 | the email joins the waiver through steergen's register | `contains(subject, waiver_id)` of the finalize call |
| T14 | the finalize's waiver is the one issued for its booking (`↑booking`, write-once `waiver`) | the finalize's `waiver_id` appears in the output of a `request_waiver` of the same booking id |
| Obligations (`F`) | `done` is refused while an obligation is pending | the same, written in the spec: nothing may follow `done` (its tool description says so), so an `after` obligation still owed makes `done` unsatisfiable. Agent-C's closed-model path never calls `can_end` itself. |
| Disjunctions over many events | per event | `before(..) \|\| before(..)` at the top level: per trace (as above) |
| T11 | a violation, when the user stated an Urgent Business Need, owes a flag citing it | Agent-C's nested `after`: after an urgent request, `exists(done())` and every violation is followed by such a flag. The direct form, `exists(user_request(..not urgent..)) \|\| after(..)`, made z3 time out (120 s) on every check of the travel spec, and Agent-C treats a timeout as a refusal. |

Rules over one sequence per item / software / route in steergen (slices) are written with
argument equality (`i2 == i`). Names are compared exactly; the steergen mapper lowercases
software names and routes.

## Solver time

All three specs go into one Agent-C checker. Each rule alone checks in about 0.1 s. Two
problems showed up only when the rules were combined:
- `add_spec`'s up-front satisfiability check of the software spec (no trace) hits z3's
  120 s timeout. That check decides no call (only Agent-C's demo `__main__` reads it), so
  `AgentCGuard` caps it at 5 s and records the result. The per-call checks keep Agent-C's
  120 s.
- T11 in its direct form: see the table above.
