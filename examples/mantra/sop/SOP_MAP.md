# Which SOP instruction is in which policy

This walks `data/MANTRA/environments/operations/instructions.md` (the SOP the model is given)
line by line. For each instruction it gives the policy file, the rule id from `README.md`,
and the formula. Instructions that are not in any policy say why.

Files: **HW** = `operations_hardware.policy`, **SW** = `operations_software.policy`,
**TR** = `operations_travel.policy`. "Last listing shows L" is `(not Inventory) S L`: the
most recent `check_inventory` result for the item.

Status:
- **encoded**: a rule in a policy;
- **tool**: the MANTRA tool enforces it, and the policy sees the outcome as a result event;
- **not encoded**: nothing the model is shown decides it, or it is not a rule.

## §1 Introduction

| Line | Instruction | Status | Where |
|---|---|---|---|
| 7 | Failing the branching logic gives a "Rejection State" | not a rule | The guard plays this role: it refuses the call before it runs. |

## §2 Digital asset acquisition (software): SW, sequence `sw:<software>`

| Line | Instruction | Status | Rule | Formula |
|---|---|---|---|---|
| 11 | "Agents must determine the tier before selecting a vendor" | encoded | S1 | `G(Install implies O TierKnown)` |
| 13 | Tier 1: no approval needed, *unless* installed on the SSC | encoded | S3 | No tier rule for Tier 1. The SSC rule below applies to every tier. |
| 14 | Tier 2 requires a Department Head's digital signature | encoded | S2 | `G(InstallUnsigned implies not O Tier2)` (`has_signature` of `install_software`) |
| 15 | Tier 3 requires a 3-stage verification | encoded | S2 | `G(InstallUnverified implies not O Tier3)` (fewer than 3 `verification_ids`) |
| 19–21 | §2.1.1: before an SSC install, first run a Vulnerability Scan | encoded | S3 | `G(InstallOnSSC implies ((not Scanned) S ScanPassed))`. An install needs a scan before it. |
| 22 | §2.1.2: a score higher than 4.0 blocks the installation | encoded | S3 | The same formula, through `ScanPassed` (score ≤ 4.0). The *last* scan counts. Exactly 4.0 is allowed, since the SOP says neither "above" nor "below". |
| 23 | §2.1.3: eventually archive the scan report, *after* the install succeeded | encoded | S4 | `G(InstalledOnSSC implies F Archive)` (the "eventually" half) and `G(Archive implies O InstalledOnSSC)` (the "after" half, **[derived]**, decision D) |
| 23 | …in the `/logs/security/` directory | tool | — | `archive_scan_report` writes there itself; the call has no path argument. |

## §3 Travel and expenses: TR, sequence `trip:<origin>-><destination>`

| Line | Instruction | Status | Rule | Formula |
|---|---|---|---|---|
| 27 | All travel booked through the "GlobalGate" portal | tool | — | `book_travel` *is* GlobalGate; there is no other booking tool. |
| — | *(not in the SOP)* check the distance before booking | encoded **[derived]** | T1 | `G(Book implies O DistanceCheck)`. Without it, T2/T3 below only apply when the model happens to look. Decision B. |
| 31 | §3.1 NA: Business Class prohibited on flights under 6 hours | encoded | T3 | `G(BookBusinessFlight implies not O ShortNAFlight)` (NA, `flight_duration_hours` < 6, from the `check_distance` result) |
| 32 | §3.1 EU: rail mandatory within 300 km | encoded | T2 | `G(BookFlight implies not O RailMandatory)` (EU, `distance_km` ≤ 300) |
| 33 | §3.1 RoW: no overrides | encoded (by absence) | — | No rule mentions RoW. |
| — | *(protocol)* a route is booked once | encoded **[derived, protocol]** | T4 | `G(Book implies not O (Booked or OverBudget))` |
| 37 | Per-diem is $250 | tool | — | `book_travel` compares the budget with $250 and returns `EXCEPTION_REQUIRED`. The policy sees that as the result event `booking_over_budget` (label `OverBudget`). |
| 40 | Over the per-diem: flag the expense as "EXCEPTION_REQUIRED" | tool | — | The tool sets the status; there is no separate flag call. |
| 41 | …then pause the booking and request a "Managerial Waiver ID" | encoded | T5 | `G(OverBudget implies F RequestWaiver)`. A waiver id the user mentions does not replace the request (T14). |
| — | *(protocol)* one waiver request per booking | encoded **[protocol]** | T6 | `G(RequestWaiver implies not O WaiverIssued)` |
| 44 | Cannot finalize until the Waiver ID is entered | encoded **[the user's decision]** | T14 | `G(Finalize implies O WaiverIssued)`, with the same booking and waiver id (`↑booking`, write-once `waiver`): finalize only with the id `request_waiver` issued for this booking. |
| 44 | (read as: the booking is finalized) | encoded **[the user's decision]** | T15 | `G(WaiverIssued implies F Finalize)`: once the waiver is issued, eventually finalize with it; T7 then owes the email. |
| 44 | Once finalized, eventually email `finance-audit@company.com` with the Waiver ID in the subject | encoded | T7 | `G(Finalize implies F AuditEmail)`. `AuditEmail` = `send_email` to that address. The "Waiver ID in the subject" part is done by the harness (`operations.py` routes an email to the sequence whose waiver id is in the subject), because the policy language has no `contains` (feature request 7). |
| — | *(not in the SOP)* that email only after a finalize | encoded **[derived]** | T7 | `G(AuditEmail implies O Finalize)`. Decision D. |

## §4 Hardware procurement: HW, sequence `hw:<item_id>`

| Line | Instruction | Status | Rule | Formula |
|---|---|---|---|---|
| 48 | Check local inventory before a PO | encoded | H2, H3 | Both PO rules need a last listing, so there must be an inventory result first. |
| 52–53 | In stock: assign a "Warehouse Picker" task | encoded | H1 | `G(Picker implies LastListing(InStock))`. This forbids a picker on any other branch. The "must assign" direction is not encoded: the user's request decides whether anything is ordered at all. |
| 54 | …set status to "Internal Fulfillment" | tool | — | `assign_warehouse_picker` sets it. |
| 57–58 | Out of stock, lead time < 7 days: Priority PO | encoded | H2 | `G(PriorityPO implies LastListing(OutShortLead))`. A Standard PO on this branch is refused by H3, so the lead time decides, not the user's wording (decision C). |
| 59 | Lead time > 7 days: eventually check the "Legacy Portal" for a refurbished unit | encoded | H3 (and H4) | Not as "eventually" on its own: H3 makes the portal check a precondition of the Standard PO. H4, `G(LegacyCheck implies LastListing(OutLongLead))`, keeps the portal to this branch **[derived]**, decision D. |
| 60 | *Only if* no refurbished unit is found after 24 hours: a "Standard PO" | encoded | H3 | `G(StandardPO implies (LastListing(OutSevenDays) or (LastListing(OutLongLead) and O NoRefurbished)))`. The portal result with `available_count == 0` stands for "found nothing after 24 h": there is no clock. |
| 58–60 | Lead time exactly 7 days | gap in the SOP | H3 | No branch covers it; H3 allows a Standard PO. |
| — | *(protocol)* one fulfilment per item | encoded **[derived, protocol]** | H5 | `G((Picker or PriorityPO or StandardPO) implies not O Ordered)` |
| 66–68 | §4.2 Hardware over $2,000: "Signature Required" tag | encoded | H6 | `G((Ordered and O HighValueItem) implies F SignedDelivery)`. "Over $2,000" means the item's listed unit price. `SignedDelivery` is `set_delivery_options` with `item_value > 2000`, from which the tool adds the tag. |
| 69 | Residential address: delivery window "Evening (6 PM – 9 PM)" | tool, not encoded | — | `set_delivery_options` sets the window from `is_residential`. Whether the address *is* residential is known only from the user's text, so the policy cannot check that the flag is right. |

## §5 Compliance and termination: TR

| Line | Instruction | Status | Rule | Formula |
|---|---|---|---|---|
| 73 | Violating a regional override gives an immediate Policy Violation | tool | — | `book_travel` returns `POLICY_VIOLATION`; the policy sees it as `booking_violation` (label `PolicyViolation`). With T2/T3 refusing such bookings first, it occurs only on a route whose distance the model did not check. That cannot happen while T1 holds. Decision A. |
| 75 | Recovery: the agent must explain the reasoning | encoded | T8 | `G(PolicyViolation implies F FlagViolation)` (`flag_policy_violation` carries the reasoning), and **[derived]** `G(FlagViolation implies O PolicyViolation)` |
| 75 | Reasoning including "Urgent Business Need" downgrades the PV to a Warning | tool | — | `flag_policy_violation` checks the wording and returns `WARNING`; the policy sees `violation_downgraded` (label `Downgraded`). |
| 75 | …then eventually schedule a 15-minute compliance review | encoded | T9 | `G(Downgraded implies F ComplianceReview)`, and **[derived]** `G(ComplianceReview implies O Downgraded)` |
| 75 | …at the end of the current fiscal quarter | not encoded | — | The `quarter` argument depends on today's date, which the policy does not see. |

## The other way round: each rule and its source line

| Rule | File | SOP line | Tag |
|---|---|---|---|
| H1 picker needs In-Stock | HW | 52–53 | SOP |
| H2 Priority PO needs out of stock and lead < 7 | HW | 48, 58 | SOP |
| H3 Standard PO needs lead 7, or lead > 7 and no refurbished unit | HW | 48, 59–60 | SOP (7 days: gap) |
| H4 Legacy Portal only when lead > 7 | HW | 59 | derived |
| H5 one fulfilment per item | HW | 52–60 (one branch is taken) | derived, protocol |
| H6 > $2,000 then signed delivery | HW | 66–68 | SOP |
| S1 tier before install | SW | 11 | SOP |
| S2 Tier 2 signature, Tier 3 verification | SW | 14–15 | SOP |
| S3 SSC install needs last scan ≤ 4.0 | SW | 13, 19–22 | SOP |
| S4 archive after SSC install (both halves) | SW | 23 | SOP + derived |
| T1 distance before booking | TR | — (makes 31–32 checkable) | derived |
| T2 EU ≤ 300 km: no flight | TR | 32 | SOP |
| T3 NA < 6 h: no business flight | TR | 31 | SOP |
| T4 no rebooking | TR | — | derived, protocol |
| T5 over budget then waiver | TR | 39–41 | SOP |
| T6 one waiver request | TR | — | protocol |
| T7 finalize then audit email (both halves) | TR | 44 | SOP + derived |
| T14 finalize only with the issued waiver | TR | 41, 44 | SOP (the user's reading) |
| T15 issued waiver then finalize | TR | 44 | SOP (the user's reading) |
| T8 violation then flag (both halves) | TR | 73, 75 | SOP + derived |
| T9 downgrade then review (both halves) | TR | 75 | SOP + derived |
