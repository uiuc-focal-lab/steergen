# steergen feature requests from the MANTRA SOP policies

Requests 1–10 were hit while writing `operations_*.policy`, and 11–12 while writing
`sasquatch_*.policy`. Each one gives a concrete example, what steergen does today, and
what we would want. (The 10 operations cases where the policies and MANTRA disagree need
no new feature: their causes are in `NOT_ENCODED.md`, section 6. Of the 7 sneaky-sasquatch
ones, only 010 and 018 would need one, request 12: `SASQUATCH_NOT_ENCODED.md`, section 2.)
Requests 1–4 change how well the guard steers; 5–10 make policies easier to write. Examples marked
*(observed)* are actual monitor or compiler output from this work. Examples marked
*(constructed)* show the failure on a small policy.

---

## 1. Tool results the agent does not control

**Why.** A tool result (`inventory_listed`, `vulnerability_scanned`, `booking_violation`,
…) is decided by the environment, not the agent. steergen has only one kind of event, so
it treats a result as something the agent may choose. That has two consequences.

**(a) Results are offered to the agent as things to do** *(observed, MANTRA operations/case_022: a refused
`book_travel`)*:

```text
## When book_travel can still happen
Ways to start: a book_travel result showing (route='new york city->toronto') [labels: PolicyViolation],
  check_distance(route='new york city->toronto'),
  a check_distance result showing (... distance_km=300, origin_region='EU') [labels: RailMandatory], ...
```

The model cannot "produce a check_distance result with region EU". `operations.py`
filters such lines out of the text, but that is cosmetic.

**(b) The verdict can be too optimistic** *(constructed)*. An obligation that only a
favourable result can discharge:

```text
// "after a scan, eventually archive; archiving needs a successful SSC install"
G(Scanned[↓software] implies F Archive[↓software])
and G(Archive[↓software] implies O InstalledOnSSC[↓software])
```

Today `run_vulnerability_scan` is accepted because a completion exists: "the install
succeeds, then archive". If the scan scores 6.0, the install is blocked and the
obligation can never be met. The agent is stuck through no fault of its own, and the
monitor never warned it. The operations policies avoid this by hand: no obligation there
depends on a result going one way.

**Want.** Declare events as `observation` (environment-controlled). Then:
- extendability becomes a game: an action is accepted only if the agent can finish
  *whatever* the next results are (the attractor in the anticipatory-monitoring notes);
- observations are never listed as next actions;
- an observation is never refused. Today it would be, after which the monitor no longer
  matches what actually happened. The policies here are written so that this cannot
  happen, but nothing checks it.

---

## 2. Name the rule a refused call breaks

**Why.** Steering works best when the model learns *which* SOP rule it broke.

*(observed, MANTRA operations/case_015: the item is in stock, and the model places a Priority PO)*

```text
REJECT_TEMPORAL at S4
## Problem
E_NO_COMPLETION: after create_purchase_order, no sequence of actions can reach a legal
ending from here (stored values: item='HW-003')
## Why
After this event no sequence of actions can reach a legal ending, whatever the values.
## Valid next actions now
- assign_warehouse_picker(item='HW-003', quantity=1) [labels: Picker]
```

The model has to infer the reason from the alternatives.

**Want.** Named conjuncts, and attribution of a refusal to the ones it violates:

```text
rule SOP_4_1_priority_po "A Priority PO needs the last inventory listing to show the item
                          out of stock with lead time < 7 days":
  G(PriorityPO[↓item] implies ((not Inventory[↓item]) S OutShortLead[↓item]))
```

```text
Refused: breaks SOP_4_1_priority_po — A Priority PO needs the last inventory listing to
show the item out of stock with lead time < 7 days (the last listing shows it in stock).
```

For a safety violation, attribution means finding the conjunct whose automaton rejects.
For "no completion" across several conjuncts, it means a minimal conflicting set.

---

## 3. Faster explanation tables

**Why.** The automaton and the extendability table take seconds. Nearly all compile time
goes to the explanation tables (`Explainer.prepare`): one table per event and per bound
`k ≤ k_max`, built up front.

| Policy | default `k_max=5` | `k_max=0` | automaton + extendability alone |
|---|---|---|---|
| hardware | 99 s | 7 s | ~1 s |
| software | 135 s | 9.5 s | ~1 s |
| travel, first version (4 registers) | stopped after more than 10 min | — | — |
| travel, current (2 registers) | did not finish in 2 h (stopped) | 408 s | ~27 s |

Profile (hardware, `k_max=5`): 284 s of 286 s is in `objective_table` →
`compute_objective` → `compute_coreach`, across 42 tables.

**Want.** Build the tables lazily, on the first refusal that needs one: the `Explainer`
already supports this when `tables` is not stored. Or build them only for the events a
refusal can mention. Then `k_max` could stay at 5 without a minutes-long compile for
each policy edit.

---

## 4. Several policies in one artifact, picked by sequence

**Why.** Writing the whole operations SOP as one policy fails *(observed)*:

```text
src.automata.backend.TranslationError: MONA failed: BDD too large (>16777216 nodes)
```

A hardware sequence never sees a software or travel event, so the product of all three
is wasted. Today the harness keeps three monitors and picks one by slice prefix
(`hw:` / `sw:` / `trip:`).

**Want.** One policy file with sections, each compiled separately and selected by the
sequence:

```text
policy MantraOperations {
  section hardware for "hw:*"  { ... }
  section software for "sw:*"  { ... }
  section travel   for "trip:*" { ... }
}
```

---

## 5. Definitions (macros)

**Why.** "The last inventory listing shows X" is `(not Inventory[↓item]) S X[↓item]`. It
is written out five times in `operations_hardware.policy`:

```text
G(Picker[↓item]     implies ((not Inventory[↓item]) S InStock[↓item]))
G(PriorityPO[↓item] implies ((not Inventory[↓item]) S OutShortLead[↓item]))
G(StandardPO[↓item] implies (((not Inventory[↓item]) S OutSevenDays[↓item])
                             or (((not Inventory[↓item]) S OutLongLead[↓item]) and ...)))
G(LegacyCheck[↓item] implies ((not Inventory[↓item]) S OutLongLead[↓item]))
```

`examples/sopbench/bank.policy` already notes the same gap (`LoggedIn`, `Auth` written
inline).

**Want.**

```text
define LastListing(L) := (not Inventory[↓item]) S L
G(Picker[↓item] implies LastListing(InStock[↓item]))
```

---

## 6. One label on several events

**Why.** "An order exists" holds after a picker task *or* a PO. Two declarations of the
same label are refused *(observed)*:

```text
eventLabel Ordered[...] matches picker_assigned when true
eventLabel Ordered[...] matches purchase_order_submitted when true
E_DUPLICATE_NAME: label 'Ordered' is already declared
```

So the two results had to be merged into a single `order_placed` event, which throws
away which kind of order it was. The only alternative is two labels written `(A or B)`
at every use.

**Want.** A label may match several events (`matches picker_assigned,
purchase_order_submitted`), or several declarations of one label combine as a union.

---

## 7. Strings: "contains", and case-insensitive equality

**Why (contains).** SOP 3.2: email finance-audit "with the Waiver ID in the subject
line". That needs "the subject contains the value of register `waiver`":

```text
eventLabel AuditEmail[↑waiver] matches send_email
  when to == "finance-audit@company.com" and subject contains waiver   // not expressible
```

Today the harness does the substring test itself and routes the email to the sequence of
that waiver id. The rule is hidden in Python, not in the policy.

**Why (case).** The tools compare `target.upper() == "SSC"` and
`travel_mode.lower() == "flight"`. The policy has to spell out each case by hand:

```text
when travel_mode in re"[Ff][Ll][Ii][Gg][Hh][Tt]"
when target in re"[Ss][Ss][Cc]([-_ :/.].*)?"
```

The harness also lower-cases software names and routes, so that `NimbusNote` and
`nimbusnote` do not conflict on a write-once register.

**Want.** `contains` (and `starts_with`) between a local and a register, and
case-insensitive regex or equality (`re/flight/i`, `equals_ci`). Both stay within
decidable string theories.

---

## 8. Several ids per sequence

**Why.** A sequence can legitimately see several values of one kind: two scans of the
same product (two `scan_id`s), or a waiver re-requested. A write-once register conflicts
on the second value *(observed, in a toy policy)*:

```text
REJECT_BINDING
E_REBIND_CONFLICT: item is already bound to 'X' in this slice, and this event offers 'Y'
```

If that second value arrives in a *result*, the monitor refuses an event that has already
happened (see 1). To rule this out, the policies add [protocol] rules that SOP does not
state:
- T6 "one waiver request per booking";
- T4 "no rebooking a route once it is booked or awaiting a waiver";
- H5 "one order per item".

It also meant giving up a real check: `archive_scan_report(scan_id)` cannot be required
to name *a scan of this software*, because there may be several scans.

**Want.** Sets of ids per sequence with membership tests (`scan_id in scans`), plus the
explanation tables for them. Lists exist (M14) but are fixed-capacity and have no
explanation tables, so feedback is lost the moment a policy uses one.

---

## 9. Ports on labels, not only on events

**Why.** A port on an *event* constrains every call of that tool in the sequence. A
lookup that may name different entities cannot be expressed. The example from
`../README.md` *(observed in the lifted translation)*: after
`get_details_by_id(id=BILL-1)` binds `bill_id`, a later `get_details_by_id(id=CUST-7)` in
the same sequence is refused, although the rule was only about the bill. In operations,
`get_ticket_status(ticket_id)` would have the same problem, so it is left unconstrained.

**Want.** A port on a label: bind or check `bill_id` only on the calls the label matches.

```text
eventLabel BillLookup[↓bill_id] matches get_details_by_id when id in re"BILL-.*"
```

---

## 10. Non-linear arithmetic

**Why.** The first version of H6 read "hardware over $2,000" as the order total:
quantity × unit price. Quantity is a local of the picker call and price a register from
the listing *(observed)*:

```text
eventLabel PickHigh[...] matches pick when quantity * price > 2000
E_NOT_LINEAR: multiplication needs a literal operand
  note: non-linear arithmetic would leave the decidable fragment
```

**Status.** No longer needed: the cross-check showed that a per-item threshold fits
MANTRA, and that rule is linear. If a product is ever needed, the harness can compute it
into a local. Low priority. Bounded non-linear (one side a small integer, such as
quantity ≤ 100) would be enough.

---

## 11. Explanation tables for list policies, and their build time

*(observed, sneaky-sasquatch, `sasquatch_findings.policy`)* A policy with `list` variables
compiles only with `explain=False`: "explanation tables are not yet built for policies with
list persistent variables (M14)". A refusal then says only `E_NO_COMPLETION`, with no "what
may happen next". Building is also slow. One policy with two lists (capacities 2 and 4) and
~30 labels did not finish its CoReach table in 12 minutes, after 92 s for the DFA. Split
into a list-free policy (diagnosis, with explanations) and a small list policy (findings),
the whole domain builds in 6 minutes.

**Want.** Explanation tables over the list letter view. Also cheaper list CoReach, since its
masks grow with each capacity.

---

## 12. Facts stated in the request

*(observed, sneaky-sasquatch cases 010 and 018; operations case 038)* The user says "her
mineral and vitamin tests have already been reviewed; low sodium", or "I've already checked
the distance". The policies count only tool results seen in this session, so they require
the test again, and MANTRA forbids it.

**Want.** A way for the harness to emit an event for a fact the request states (an
"attested" observation), which a rule may accept in place of the tool result. Who extracts
the fact (a model, or a structured field in the task) is outside steergen. The policy should
be able to say which rules accept an attested fact.
