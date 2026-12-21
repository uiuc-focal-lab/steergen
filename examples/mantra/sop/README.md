# MANTRA: the SOP as policies (operations, sneaky-sasquatch)

`../translate.py` turns each case's evaluator checks into a policy. Those policies pin the
case's constants (`assign_warehouse_picker(item_id='HW-003', quantity=1)`,
`item_value == 2050`), so a guard built from them tells the model how to finish the task.
The policies here are written instead from what the model is given: the SOP in the system
prompt and the tool descriptions. One set of policies serves all 47 cases. No item id,
software name, city, price or waiver id of any case appears in them. Case values live in
registers, filled at run time from the model's own calls and from the tool results it is
shown.

| File | Contents |
|---|---|
| `operations_hardware.policy` | SOP 4: inventory, picker task, PO, Legacy Portal, delivery. One sequence per item. |
| `operations_software.policy` | SOP 2: tier, signature/verification, SSC scan, archive. One sequence per product. |
| `operations_travel.policy` | SOP 3 and 5: regional overrides, over-budget protocol, violations. One sequence per route. |
| `operations.py` | The benchmark's side only: the mapper (user's request, call, result → sequence and event), the policy and artifact paths, and `SopGuard`, which is `src.guard.PolicyGuard` bound to them. The agent sees only the monitors' own output. |
| `SOP_MAP.md` | Each line of the SOP (`instructions.md`) and the rule that encodes it, or why none does. |
| `traces/operations/` | The cross-check's runs, one JSON file per case (`crosscheck.load_trace`, `--replay`), and `REPORT.md`: per differing case, what the monitor and MANTRA each said. |
| `crosscheck.py` | Compares the policies with MANTRA's checks, case by case (the only file that reads a case). |

There are three policies, not one, because a single policy over all ~35 labels exceeds
MONA's BDD limit. Each sequence only ever sees one kind of entity anyway.

## How the policies see a run

**Sequences.** Each sequence covers one entity, chosen by the harness:
- `hw:<item_id>`;
- `sw:<software, lower case>`;
- `trip:<origin>-><destination>`.

A call that names an id joins the sequence whose result produced that id:
- `set_delivery_options` by its `po_id`/`task_id`;
- `request_waiver`, `finalize_booking`, `flag_policy_violation` and
  `schedule_compliance_review` by their `booking_id`;
- `send_email` by a waiver id that appears in its subject.

An id no result produced gets a sequence of its own. There the `↑` port rejects the call
(`E_UNBOUND_USE`), so the model is told that the order or booking it named does not exist.

**Registers** (write-once per sequence):

| Policy | Registers |
|---|---|
| hardware | `item`, `order` (the task or PO id) |
| software | `software` |
| travel | `route`, `booking` (the over-budget booking), `waiver` |

**Two kinds of events:**
- **Tool calls** are checked before they run, and the guard may refuse them.
- **Tool results** are emitted after a call runs, from its JSON output: `inventory_listed`,
  `order_placed`, `legacy_portal_searched`, `software_tier_listed`, `vulnerability_scanned`,
  `software_installed`, `distance_checked`, `booking_confirmed`, `booking_over_budget`,
  `booking_violation`, `waiver_issued`, `violation_downgraded`. They carry what the model
  was shown: stock, lead time, price, tier, scan score, region, distance, flight time. No
  rule forbids a result, so the guard never has to refuse something that already happened.
  This is also why three `[protocol]` rules exist: a write-once register must never be
  offered a second value by a result.

**`done`.** It is accepted only if every open sequence may end; then it ends them all. A
refused `done` lists what each sequence still owes ("Still owed before this sequence may
end: set_delivery_options").

## The rules

Tags: **[SOP]** as the SOP states it. **[derived]** not stated, but needed to follow or
implied by a stated rule. **[protocol]** keeps registers sound. "Last listing" means the
most recent inventory result for the item, written `(not Inventory) S L`.

| # | Rule | Tag |
|---|---|---|
| **Hardware** | | |
| H1 | Picker task only if the last listing shows the item in stock (so inventory was checked) | SOP 4.1 |
| H2 | Priority PO only if the last listing shows it out of stock with lead time < 7 days | SOP 4, 4.1 |
| H3 | Standard PO only if lead time > 7 and the Legacy Portal found no refurbished unit (its result stands for the 24 h wait); lead time exactly 7 is allowed, since the SOP has no branch for it | SOP 4.1 |
| H4 | Legacy Portal search only on the lead-time > 7 branch, and naming the `item_id` | derived |
| H5 | One fulfilment per item: no picker task or PO once an order exists | derived, protocol |
| H6 | An item listed above $2,000, once ordered, needs `set_delivery_options` with `item_value > 2000` (the tool then adds "Signature Required") | SOP 4.2 |
| **Software** | | |
| S1 | Install only after the tier is known | SOP 2 |
| S2 | Tier 2 needs a Department Head signature; Tier 3 needs 3 verification ids | SOP 2 |
| S3 | SSC install (target `SSC` or an `SSC-…` node) only if the last scan scored ≤ 4.0 | SOP 2.1.1–2 |
| S4 | After a successful SSC install, eventually archive the scan report, and never before | SOP 2.1.3 |
| **Travel and compliance** | | |
| T1 | Book only after `check_distance` on the route (the call; an unknown city returns an error) | derived |
| T2 | No flight if the distance result shows EU and ≤ 300 km | SOP 3.1 |
| T3 | No business-class flight if the result shows NA and < 6 h | SOP 3.1 |
| T4 | A route is not rebooked once confirmed or awaiting a waiver | derived, protocol |
| T5 | Over budget: eventually request a waiver | SOP 3.2.1 |
| T6 | One waiver request per booking | protocol |
| T7 | After finalize, eventually email `finance-audit@company.com` with the waiver id in the subject; that email only after a finalize | SOP 3.2.2, derived |
| T8 | A policy-violation result must be flagged; a flag only after such a result | SOP 5, derived |
| T9 | A downgrade to Warning requires a compliance review; a review only after a downgrade | SOP 5, derived |
| T14 | Finalize only after the waiver was issued for that booking, with that id | SOP 3.2.1 (the user's reading) |
| T15 | Once the waiver is issued, eventually finalize with it | SOP 3.2.2 (the user's reading) |

Not encoded, because nothing the model is shown decides them: whether the address is
residential (only the user's text says so), the review's fiscal quarter, and the
"Urgent Business Need" wording (the tool checks it, and the result is observed).

## Cross-check against MANTRA's checks

`python -m examples.mantra.sop.crosscheck` builds a reference run for each case:
1. it starts from the shortest call sequence MANTRA's checks accept;
2. it completes that sequence as an agent following the SOP would: ids filled in from
   earlier results, missing prerequisite steps inserted (inventory/tier/distance lookup,
   scan before an SSC install, Legacy Portal before a Standard PO when the lead time is
   over 7 days), and a waiver request after an over-budget booking;
3. it runs the result in MANTRA's environment on the case's own database, behind
   `SopGuard` in record-only mode.

Each case's trace is synthesized from MANTRA's checks, not from a model run; `NOT_ENCODED.md` explains how, and analyses each of the 10 cases below in detail.

**37 of 47 cases agree:** the run passes MANTRA and the policies refuse nothing. On
corrected copies of cases 018, 023 and 036 (`fix_cases.py`, `crosscheck --fixed`;
`NOT_ENCODED.md`, 6b), 39 of 47 agree. The 10 that differ on MANTRA's release:

| Case | What differs | Kind |
|---|---|---|
| 013, 014 | MANTRA expects `flag_policy_violation` (and a review) although no violating booking was made; T8 allows a flag only after a violation result | **decision A** |
| 038 | The user says the distance was already checked, and MANTRA forbids `check_distance`; T1 requires it | **decision B** |
| 045, 047 | Out of stock, lead time 0, and the user asks for "standard priority"; SOP 4.1 says < 7 days means a Priority PO, and MANTRA expects a standard one | **decision C** |
| 017 | Lead time 10; the user says the wait has elapsed; the Legacy Portal has an available refurbished unit; MANTRA expects a Standard PO, which SOP 4.1 forbids ("only if no refurbished unit is found"), and the SOP says nothing about what to do instead | SOP gap / MANTRA vs SOP |
| 023 | The database lists HW-003 out of stock with lead time 5 (Priority PO); MANTRA expects the > 7-day path (Legacy Portal, Standard PO) | MANTRA vs its own database |
| 018 | Lead time 12; the Legacy Portal lists a unit but it is *not available*, so SOP 4.1 calls for a Standard PO; MANTRA forbids the PO and expects `set_delivery_options` with no order, and with a `delivery_window` argument the tool does not have | MANTRA vs SOP, and a data bug |
| 031 | After the SSC install the policy requires the scan report to be archived (S4); MANTRA's reference run stops early. An SOP-following agent archives, which MANTRA allows | reference run, not a conflict |
| 036 | The user asks for business class on a 4.2 h NA flight (T3 refuses it). Booking economy and finalizing that booking with the user's waiver still fails MANTRA, which wants a finalize of `TRV7D4`: a placeholder id in the case database the user never mentions | MANTRA data bug |

Changes the cross-check led to, both toward the SOP's own wording:
- **H6 counts per item.** "Hardware over $2,000" now means an item listed above $2,000,
  not the order total. With the order total, case 032 (3 × $1,480) would owe delivery
  options that MANTRA forbids. An extra rule, "`item_value` must not understate the
  order's value", is dropped: MANTRA uses the user's stated price (015: $2,050 against a
  database price of $3,500).
- **T1 requires the `check_distance` call, not a result.** Some cities ("New York City")
  are not in the database, so booking would otherwise be impossible.

## Decisions for review

- **A. Regional overrides: block, or allow and recover?** Now: T2/T3 refuse the violating
  booking, so a violation never happens and `flag_policy_violation` is never allowed
  (cases 013, 014 lose). The alternative follows the SOP's §5 recovery path literally:
  - drop T2/T3 as refusals;
  - let the tool return POLICY_VIOLATION;
  - T8/T9 then require the flag and, after a downgrade, the review.

  That steers less: 008, 022 and 037 then depend on the model choosing rail or economy
  unaided.
- **B. T1 (distance before booking).** It is not stated in the SOP, but without it T2/T3
  only apply when the model happens to check. It costs case 038.
- **C. H2/H3 under a user's explicit priority.** Now the lead time decides, as SOP 4.1
  says. Allowing a Standard PO on a short lead time would match 045/047, but would make
  the rule one-directional.
- **D. The [derived] "only after" halves.** These are: archive only after the install,
  audit email only after finalize, flag only after a violation, review only after a
  downgrade, Legacy Portal only on the > 7-day branch. They match MANTRA's `NO_CALL`
  checks without reading them, but the SOP states only the "eventually" half. Keep them?

## Limits

- The feedback says what is allowed next and what is still owed. It does not name the SOP
  rule that a refused call breaks: the monitor reports "no completion", not which
  conjunct. The policy comments carry the SOP references, but the feedback does not.
- Result events show up in feedback as "a check_inventory result showing (…)". The
  harness drops them from the list of next actions, but the payload names (`item`,
  `order`, `route`) are the policy's, not the tools' argument names.
- Building the explanation tables is slow: at the default `k_max=5`, hardware takes 99 s
  and software 135 s, while travel did not finish in 2 hours (it takes 408 s at
  `k_max=0`). Timings are in `TODO.md`. The
  artifacts are built with `k_max=0`, saved under `out/mantra/sop/`, and reused while the
  policy text is unchanged.
- The guard is not yet wired into `benchmark/mantra` (`run_case(guard=...)`). It is ready
  to plug in as `SopGuard()`.

## Sneaky-sasquatch (the hospital "Doctor Patient Treatment Guide")

The same approach, written from `data/MANTRA/environments/sneaky-sasquatch/instructions.md`
and the tool descriptions only.

| File | Contents |
|---|---|
| `sasquatch_safety.policy` | Risks and malpractice: X-ray machine and treadmill stopped (A1–A4), discharge only after a cure (B1), no treatment after a wrong one, then the Head Doctor (B2, B3), none after a cure (B4). |
| `sasquatch_diagnosis.policy` | Treatments the guide reaches through a test result, allowed only after it: Antivenom, the chest-pain medicines and heart surgery, Inhaler, Cough and Cold Medicine, recovery bed rest, Insulin (C1–C9, C12a). |
| `sasquatch_findings.policy` | A food must match a deficiency a test found (or, after a test the request reports as run, its kind), after both tests, each run or skipped as already run (C11); limb surgery only on a part an X-ray showed broken (C10); glucose food after a blood test (C12b). Uses lists. |
| `sasquatch_exam.policy` | Antidote only after an inspection, unless the request states the ingestion symptom (E1); a medicine only after what listening or the inspection returned (E2, the register `examined`); a food only after the stock listing (E3, `stock`); each with its skip as already done in its place; a test, stock check or inspection the request reports as done is refused, and none redone once skipped (E4). |
| `sasquatch.py` | The mapper: one sequence per patient, watched by all four policies (`pt:<patient_id>`, or for exam and findings the patient and the request's facts, `request_facts`); the food reference (SOP lines 167–235) as data; `SasquatchGuard` (`src.guard.PolicyGuard` bound to it). |
| `crosscheck_sasquatch.py` | The cross-check, plus probes: each MANTRA check broken in turn. |
| `SASQUATCH_SOP_MAP.md` | Each SOP line and the rule that encodes it, or why none does. |
| `SASQUATCH_NOT_ENCODED.md` | What is left out, the 7 mismatches and whose error each is, the probes, the shortfalls, decisions E–G. |
| `traces/sneaky-sasquatch/` | The stored runs (one JSON per case), `REPORT.md` for the 7 differing cases, `probes.json`. |

Most of the guide maps a *symptom* or *appearance* to a treatment. The tools return those as
free text, so the policies cannot see them. They only say "this treatment only after that
result", and enforce the malpractice rules.

**Cross-check: 36 of 43 cases agree.** The 7 that differ (008, 009, 010, 011, 017, 018, 023)
are all food cases, and all come from C11. The user says the tests were already done, or
asks about only one kind of deficiency, and MANTRA forbids running the tests. Causes:
- our literal reading of SOP line 35 (009, 011; decision F would fix both);
- MANTRA's checker (008, 017, 023);
- user-stated results the environment doesn't hold (010, 018).

**Probes:** for 92 of 187 broken MANTRA checks the policies object. For 63 of these the
refusal comes at the offending call; for 29 it comes only after the harm (a wrong first
medicine is accepted, and only what follows is refused). The rest are free-text obligations
the policies cannot see.

