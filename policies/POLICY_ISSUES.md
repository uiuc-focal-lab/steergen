# Policy issues against the paper's model

This review covers the 19 policies behind the paper's tables, in
`paper-setups/<benchmark>/<domain>/steergen/policies/steergen/`: airline 2, telecom 3 (v5),
cabin-safety 7, operations 3, sneaky-sasquatch 4. The no-feedback arm uses the same files.
The paper's definitions come from `steergenPaper/steergenPaper/contents/3_overview.tex` and
`4_technical.tex`. Line numbers refer to the `paper-setups` copies.

Some working-tree copies under `policies/` differ from the paper's versions:

- `cabin_flight.policy` and `cabin_bomb.policy`: the working-tree versions are the older ones,
  where the phase is a write-once register and there is no `flight_phase_updated` event.
- `telecom_line.policy`: the working-tree version has one extra past-time clause.

Apply each fix to the version that will be used. A fix that doesn't depend on the paper's
version applies to both.

## Summary

| # | Issue | Policies | Severity |
|---|-------|----------|----------|
| 1 | A value that changes is passed to a call as a local, filled in by the mapper | `airline_reservation`, `cabin_flight`, `cabin_bomb`, `airline_user` | Breaks the write-once model |
| 2 | Protocol rules exist only to stop a register from getting a second value | `operations_hardware`, `operations_travel` | Restricts behaviour the SOP allows |
| 3 | A value that never changes is compared by the mapper instead of through a register | `airline_reservation`, `telecom_line` | Data dependency the policy can't see |
| 4 | One call goes to several slices or policies (fan-out), and each is checked for extendability on its own | airline, telecom, sneaky-sasquatch | A gap in the guarantee. It holds today, for an unstated reason |
| 5 | A fixed-size list can overflow on a tool result | `sasquatch_findings` | Rejects a result that can't be undone |
| 6 | Facts are read from the user's free text by the mapper | cabin-safety, operations (`request_facts`) | The paper doesn't describe it |
| 7a | The mapper fills a call's locals from earlier results (remaining case after #1) | `airline_reservation` (route check) | Data dependency the policy can't see; fails open. **Kept as a documented gap (2026-12-13)** |
| 7b | The mapper's copy of a value drifts from its write-once register | `cabin_passenger` (`level`), `operations_hardware` (`price`), `operations_travel` (route facts) | Latent #1: a result can't be undone. **Fixed (2026-12-13)** |
| 7c | The mapper routes an event using memory the policy can't check | `operations_travel`, telecom transfer, airline statuses | Wrong or missing slice; telecom fails open. **Fixed (2026-12-13)**; statuses guarded by a test |
| 7d | The mapper filters events or holds domain data | `sasquatch_findings` | Sound today; the reason is now a test (2026-12-13) |

Not an issue: `sasquatch_exam` and `sasquatch_findings` read slice-id components (`id[1]` to
`id[7]`) in their guards. An id component is fixed for the whole slice, so it acts as a
register that is set before the first event. The paper's sentence that guards may "never" use
the identifier (`4_technical.tex:27`) is stricter than needed and could be relaxed.

---

## 1. Changing values passed in as mapper locals

**The paper's model** (Section 3, Definition "Well-formed events"): each event has
persistent values, held in write-once registers per slice, and locals, which are "used only by
the event itself". Extendability and feedback are computed over registers and letters, and a
local is a free value of its own event.

**What the policies do:** a call gets a local holding "the value as last shown". The mapper
computes it from earlier events and keeps it in its Python state:

- `benchmark/tau2/airline.py`: the `Seen` record (see `call`)
- `benchmark/mantra/cabin_safety.py`: the `phase` field

**Why it matters:**

- The accept/reject decision for each call is still correct, as long as the mapper's state is
  correct.
- Extendability and the explanations treat these locals as free values. A suggested
  continuation can therefore name a value that the next real call would be refused for.
- These rules are not WOTDL formulas, which contradicts the paper's claim that the whole
  policy is one.

| Policy:line | Event | Local | Changed by | Domain |
|---|---|---|---|---|
| `airline_reservation.policy:109-121` | `update_reservation_flights` | `current_cabin`, `changes_cabin` | an earlier flight change that set a new cabin | finite |
| `airline_reservation.policy:110` | `update_reservation_flights` | `changes_flights`: the call's flights compared with the flight set as last shown | an earlier flight change | infinite (a set of flight numbers) |
| `airline_reservation.policy:139-148` | `update_reservation_baggages` | `current_bags`, used in the rule `total_bags >= current_bags` | each earlier bag update | infinite (Int) |
| `airline_reservation.policy:141` | `update_reservation_baggages` | `cabin`, which selects the free-bag allowance | an earlier flight change | finite |
| `cabin_flight.policy:49,58` | `notify_pic_and_gate_agent_of_hazmat`, `notify_pic_and_cabin_crew_of_hazmat` | `at_gate`, `in_flight`: the latest phase seen | `set_flight_phase`, or a later context load | finite |
| `cabin_bomb.policy:60` | `rapidly_deplane_for_bomb_search` | `at_gate`: the latest phase seen | `set_flight_phase`, or a later context load | finite |
| `airline_user.policy:101-115` | the four change calls | `reservation_shown`: whether this reservation was shown in another sequence | the first time it is shown; it flips from false to true once | finite, only ever turns true |

`airline_reservation` already handles the cabin correctly elsewhere. Its formula tracks
"business as last shown" with the letters `Business` and `UpdatedBusiness` and `S`. Only the
flight and bag calls take the cabin from the mapper.

The following values also change but are already encoded correctly, as letters on the result
event combined with `(not Shown) S Pred`:

- telecom bill status, roaming and data usage
- operations stock and lead time, and the last vulnerability-scan score
- sasquatch findings, held in lists

### Fix

- **Finite-domain values** (cabin, phase), *decided 2026-12-05*: move them into letters on the result events and
  require the latest one with `S`. This needs no new language features and no bound on the
  number of changes.
- **Infinite-domain values** (bag count, flight set): use a list of k+1 write-once slots for
  at most k changes. The paper already allows fixed-length lists, so decidability is
  unaffected. Three things are needed:
  - **A `last(l)` read.** Lists currently support only append (`+l`) and membership
    (`x in l`). Slots fill in order, so the symbolic state B already fixes which slot is last,
    and each table entry (q, B) can substitute that slot's variable. This is a compiler
    change; the theory doesn't change.
  - **Result events that carry the new value.** There is no bag-update result event today,
    and no event carries the flight set.
  - **A known bound k.** The paper rejects an append to a full list. When the append comes
    from a tool result, the action has already happened. tau2's `policy.md` sets no limit on
    how many times a reservation can be updated.
- **Table size:** because slots fill in order, a list of m slots reaches only m+1 register
  patterns, not 2^m.

## 2. Protocol rules that only protect a register

| Policy:line | Rule | Register | What it forbids |
|---|---|---|---|
| `operations_hardware.policy:161` | H5 | `order` | a second picker task or PO once the item has an order |
| `operations_travel.policy:149` | T4 | `booking` | rebooking a route that is confirmed, over budget, or downgraded |
| `operations_travel.policy:178` | T6 | `waiver` | a second waiver request for the same booking |

Each rule's comment says it "keeps the write-once register ... from being offered a second
id". None of them comes from an SOP line. They are sound, since they only refuse more, but
they forbid behaviour the SOP allows, and they bias the success-rate comparison.

### Fix

Hold these registers in lists of size k, then drop the rules or relax them to
`at most k`. Alternatively, keep the rules and list them as encoding restrictions in the
paper.

## 3. Values that never change, compared by the mapper

These values don't change, so they fit the model. But the comparison between events happens
in Python, and the policy only receives a ready-made Bool.

| Policy:line | Local or register | Comparison the mapper does | Fix |
|---|---|---|---|
| `airline_reservation.policy:192-195` | `user_is_owner` on `send_certificate` | the call's `user_id` compared with the owner the reservation showed | `register owner : String`, bound by `reservation_shown`; local `user_id`; `well_formed user_id == owner` |
| `airline_reservation.policy:113,119` | `keeps_route` on `update_reservation_flights` | the call's flights compared with the origin, destination and trip type shown | registers `origin`, `destination`, `trip_type`, bound by `reservation_shown`; the flights' endpoints as locals |
| `telecom_line.policy:16-21` | register `users_line` | the line's phone number compared with the number the customer was found by, in another slice | carry that number into the line's slice (in its id, or as a relayed event), then compare as registers |
| `airline_user.policy:101-115` | `reservation_shown` | whether another slice saw the reservation | make it a write-once Bool register, written true when the reservation is relayed; the calls read it (↑). A value that only flips from false to true is already write-once |

The slice routing for `set_delivery_options` (by po_id) and `send_email` (by the waiver id
in the subject) also relies on the mapper's memory. The policy re-checks it with `↑order` and
`↑waiver`, so it is covered.

## 4. Fan-out: one call checked in several slices separately

"Fan-out" here means that one tool call becomes several events, each checked by a different
monitor:

| Domain | Call or result | Monitors it goes to |
|---|---|---|
| tau2 airline | the four reservation changes | `airline_user` (the owner's slice) and `airline_reservation` (the reservation's slice) |
| tau2 airline | `user_shown` | relayed to the slice of every reservation the profile lists |
| tau2 telecom | `resume_line` | `telecom_customer`, `telecom_line`, and one event per bill in `telecom_bill` |
| tau2 telecom | `send_payment_request`, `transfer_to_human_agents` | `telecom_customer` and `telecom_bill` / `telecom_line` |
| sneaky-sasquatch | treatments (`give_medicine`, `give_food`, `perform_surgery`, ...) | up to 4 policies over the same patient |

`PolicyGuard.check` (`src/guard.py`) accepts the call when each monitor accepts its own event.
The paper's argument that "a trace is extendable iff each of its slices is extendable"
(`4_technical.tex:51`) assumes that every event belongs to exactly one slice.

**This is false in general.** Take two policies over the same id, where every `foo` call goes
to both. P1 has `G(Start → F Foo)` and P2 has `G(¬Foo)`. After `start`, each slice can still
be extended on its own, so the guard accepts `start`. But any later `foo` also lands in P2, so
no continuation satisfies both.

**Merge lemma.** Call an event *private* if each call to it maps to exactly one slice. If
every slice has a witness made only of private events (plus environment results that the
other slices accept), then the trace can be extended jointly, by running the witnesses one
after another. Each event lands only in its own slice. ∎

**Why it holds for the paper's policies:**

- airline and telecom: every formula clause is `G(past)` (no `F`, `X` or `U`), so the empty
  continuation is a witness.
- sneaky-sasquatch: only `sasquatch_safety` has obligations (`F StopXRay`, `F StopEcho`,
  `F Refer`). Their targets, `stop_xray_machine`, `stop_echo_treadmill` and
  `talk_to_head_doctor`, are declared only in `sasquatch_safety`, and they are always
  possible once owed.
- cabin-safety and operations: no fan-out.

The check for future operators was a pattern search over the formulas, not a parse.

This breaks without warning if a future obligation targets a fanned-out call. For example,
"every overdue bill is eventually sent a payment request" in `telecom_bill` would break it.

## 5. List overflow on tool results

`sasquatch_findings.policy:27-28` declares `broken : String[2]` and `deficient : String[3]`.
A third fracture result would append to a full list, which the paper rejects, and a tool result
cannot be undone. The real maximum per case was not checked.

## 6. Facts read from the user's free text

`cabin_safety.request_facts` and `operations.request_facts` turn the user's wording into Bool
registers (`complied`, `urgent`, `residential`, `pic_aware`, ...). This happens outside the
logic. The paper describes parsing tool calls into events, but not reading facts from the
user's message.

## 7. Mapper logic left after the re-encoding (audit 2026-12-06)

An audit of all five mappers (`benchmark/tau2/{airline,telecom}.py`,
`benchmark/mantra/{cabin_safety,operation}.py`, `examples/mantra/sop/sasquatch.py`) after the
2026-12-05 fixes, including the policies those fixes did not touch, looking for anything
the mapper still decides outside the policy.

### 7a. Locals filled from earlier results

This is the one remaining case of #1, and the #3 `keeps_route` fix introduced it.

| Where | Event | Locals | Filled from |
|---|---|---|---|
| `airline.py` `Mapper._legs` (`routes`) | `update_reservation_flights` | `start`, `end`, `dest1`-`dest4`, `judged` | earlier `search_direct_flight` / `search_onestop_flight` results (and reservations), which are in no sequence this policy sees |

- The rule "the route must not change" (A6, policy.md:111) depends on what the mapper
  remembers, not on the trace.
- It fails open: when the agent never searched a flight the call names, or the change has
  more than 4 legs, `judged` is false and the route rule is skipped.

**Fix:** make each search result a per-flight event (`↓origin`, `↓destination`, keyed by
flight number), and have the change call read them. Alternatively, keep it and list it as
a gap.

### 7b. The mapper's copy drifts from the write-once register

The mapper keeps the *latest* value and offers it back to later calls as a read, but the
register holds the *first* value. If the value changes:
- the second result's write is a write-once conflict (REJECT_BINDING) on something that
  already happened;
- every later read carries a value that is not the register's, so it is refused too.

| Where | Register | How it can change |
|---|---|---|
| `cabin_safety.py` (`self.level[passenger] = level`), `cabin_passenger.policy` `register level` | misconduct level | the passenger is classified again after escalating (SOP 3.7's levels) |
| `operation.py` (`self.price[item]`), `operations_hardware.policy` `↓price` on `inventory_listed` | listed price | `check_inventory` called twice |
| `operation.py` (`route_facts`), `operations_travel.policy` `↓route_known, ↓region, ↓distance, ↓has_hours, ↓hours` on both `route_unknown` and `distance_checked` | route facts | `check_distance` errors, then succeeds on a retry |

None of these happened in the recorded paper traces: the only repeated classifications
were calls that errored. They are latent.

**Fix:** for `level`, letters per level on `misconduct_classified`, read with S, as was done
for the cabin and the flight phase. For price and route facts, refuse a second write (a
guard), or the same letters-with-S treatment.

### 7c. Routing by memory the policy can't check

| Where | What the mapper decides | Effect |
|---|---|---|
| `operation.py` `_flag_slice` | a `flag_policy_violation` or `schedule_compliance_review` with an unknown booking id goes to `last_route`, the route worked on last | a guess based on recency: the flag can land on the wrong trip |
| `telecom.py` `_users_lines` | a transfer reaches the lines of the customer identified last, and only when that customer was found by phone | found by id or name, no line gets the transfer, so the line-side T8 check (not while roaming off or over the data limit) never runs: it fails open. For refuel and roaming, the documented gap goes the other way (any line counts). The two should agree |
| `airline.py` `statuses` | a flight status shown before its reservation is replayed into the reservation's sequence after `reservation_shown` | events out of order. Harmless while the rules read statuses only with `O`; wrong with S or Y |

### 7d. Filtering and domain data in the mapper

- `sasquatch.py` `_new_findings` drops a repeated finding, so it does not take another list
  slot. This is sound only because `sasquatch_findings` asks nothing but `x in broken` /
  `x in deficient`.
- The food-to-nutrient table (`FOOD_NUTRIENTS`) is a fixed map, which the paper allows, but
  it lives in the mapper, not in the policy.

### Resolution (2026-12-13)

- **7a, kept as a gap** (the user's decision). `airline_reservation.policy` has a `[gap]` comment on
  `update_reservation_flights`, and `airline.py`'s docstring points to it. A real fix needs
  one sequence per flight (a new policy); the round-trip "reaches destination" check would
  still cross sequences.
- **7b `level`:** `misconduct_classified` carries the level as a local, with letters
  `Level1`-`Level3`. Each rule reads the latest one with S: E4 needs level 2 or 3, E6, E7 and
  R2/R3 need level 3. `register level` and `Mapper.level` are gone, and a second
  classification is no longer a binding conflict
  (`test_a_passenger_classified_again_is_read_at_the_latest_level`).
- **7b price and route facts:** the mapper keeps the *first* value (`setdefault`), the one in
  the register, so its copy can't drift. A later, different result is refused by the monitor
  and logged.
  - The real cause in travel was the mapper's slice key. It lowercased and stripped city
    names, but `check_distance`/`book_travel` look cities up by exact name. So `"New York"`
    (found) and `"New York "` (not found) shared one slice and conflicted (gpt-5.6-sol
    no-feedback case_014, E_REBIND_CONFLICT).
  - The route key is now the names exactly as given. Each route then always gets the same
    answer (the DB is static), and its registers are never offered a second value.
  - A protocol rule "check a route once" was tried and dropped: it refused harmless
    re-checks in 23 traces.
  - The software key stays lowercased: its tools compare names case-insensitively.
- **7c `_flag_slice`:** `last_route` is gone. `PolicyGuard._sequence` now routes a call
  that names no sequence to the only open sequence of its part itself (and its result after
  it). With several open it asks, as before. An unknown booking with none open stays in
  `booking:<id>` (`tests/test_guard_routing.py`).
- **7c telecom transfer:** the mapper sends the transfer to every shown line of the
  customer, not only when the customer was found by phone. telecom_line's
  `O UsersLineShown` decides whether T8 applies, and the mapper no longer filters. Both
  "no lookup" cases take the sound direction, and the policy's `[gap]` comment says so.
- **7c airline statuses:** kept, now enforced: `tests/test_airline_status_reads.py` fails
  if any rule reads a status letter outside `O`, the only reading under which the replay is
  exact.
- **7d sasquatch:** `test_sasquatch_findings_lists_are_read_only_by_membership` fails if
  `broken`/`deficient` get a `len`, `last`, `prev` or `?L` read, which would make the dedup
  visible. `FOOD_NUTRIENTS` stays in the mapper (a fixed map, which the paper allows).

**Replay (2026-12-13), against the tree before these fixes:**
- cabin-safety: same refused steps on all 1,512 traces.
- operations: the same on 1,126 of 1,128.
  - gpt-5.6-sol no-feedback case_014 loses its E_REBIND_CONFLICT (the 7b fix).
  - qwen3-8b unconstrained case_022 differs: an ambiguous flag for an unknown booking is no
    longer attached to the last-checked route (the 7c fix).
  - The replay maps an agent's recorded lowercase `sequence_id` to the exact-case id, since
    the old monitor showed lowercase ids.
- telecom: same refused steps on all 3,420 traces.
- airline: same refused steps on all 1,500 traces (78 with refusals in both); the edits
  there are comments only, plus the recompile they force.

**Checked and fine:** telecom `usage_shown.over`, contract days, bill status and the phone
relay; operations hardware order routing (re-checked by `po in order`); the cabin flight
phase; every `_facts` / `_reads`, which offer back only the register's first bound value.

---

## To do

### Policies

- [x] **airline_reservation, cabin in calls:** add letters per cabin (`ResBasic`, `ResEconomy`,
      `ResBusiness`, plus the same for `flights_updated`). Express "flights may change only if
      the latest cabin is not basic economy" and the bag allowance per cabin with `S`, not with
      `current_cabin` and `cabin` locals. Remove those locals from `airline.py`.
      (2026-12-05) Done: `ResBasic/ResEconomy/ResBusiness` and `UpdatedBasic/...`; the basic-economy rule and the bag allowance are in the formula, read with S.
- [x] **airline_reservation, `changes_cabin`:** compare the call's cabin with the latest cabin
      letter, as above. Keep the call's own cabin as a local.
      (2026-12-05) Done: `CallBasic/CallEconomy/CallBusiness` against the latest cabin letter (A6).
- [x] **airline_reservation, bag count:** add a `baggages_updated` result event, then
      `list bags : Int[k+1]`, appended by `reservation_shown` and `baggages_updated`. Use the
      rule `total_bags >= last(bags)` (needs the tool change below). Choose k (see the open
      questions).
      (2026-12-05) Done: `list bags : Int[4]`, appended by `reservation_shown` and `baggages_updated`; the call's well_formed is `len(bags) < 4 and total_bags >= last(bags)` (at most 3 updates; measured max 2).
- [x] **airline_reservation, flight set (`changes_flights`):** encode the segments as a list
      (or fixed segment slots) per update, appended by `reservation_shown` and
      `flights_updated`. Alternatively, keep it as a documented gap if k × segments is too
      large.
      (2026-12-05) Done: `list itin : String[4]`, one slot per flight set ("number@date", sorted); `ChangesFlights` is `flights != last(itin)`; at most 3 changes (the 4-slot list cap; measured max 3).
- [x] **airline_reservation, `user_is_owner`:** add `register owner : String`, bound by
      `reservation_shown`; `send_certificate` gets local `user_id` and the rule
      `well_formed user_id == owner`.
      (2026-12-05) Done as written.
- [x] **airline_reservation, `keeps_route`:** add registers `origin`, `destination` and
      `trip_type`, bound by `reservation_shown`; give the call its flights' endpoints as locals.
      (2026-12-05) Done: the call carries `start`, `end`, `dest1`-`dest4` and `judged` (all its flights' routes shown, at most 4 legs).
- [x] **airline_user, `reservation_shown`:** replace the local with a write-once Bool register,
      written by a relayed "reservation shown" event, and have the change calls read it (↑).
      (2026-12-05) Dropped instead: a per-user register can't say which reservation was shown, and each change already reads a register only the reservation's own `reservation_shown` binds (A3 in the reservation's slice).
- [x] **cabin_flight:** add letters `AtGate` and `InFlight` on `flight_context_loaded` and
      `flight_phase_updated`. Make the notifications require
      `(not PhaseShown) S AtGate` / `(not PhaseShown) S InFlight`, and drop the `at_gate` and
      `in_flight` locals on the calls.
      (2026-12-05) Done: `LoadedGround/LoadedAirborne/SetGround/SetAirborne`; the write-once `context_loaded` is gone (subsumed by S).
- [x] **cabin_bomb:** the same for `rapidly_deplane_for_bomb_search`.
      (2026-12-05) Done (`Phase/Ground/PhaseSet/GroundSet`).
- [x] **operations_hardware H5, operations_travel T4 and T6:** either move `order`, `booking`
      and `waiver` to lists of size k and drop or relax the rules, or keep them and list them
      as encoding restrictions in the paper.
      (2026-12-05) Hardware: H5 dropped; `list order : String[2]`, the picker/PO calls guard `len(order) < 2`; H6 stays per order (`HighValueOrder1/2`, `SignedDelivery1/2` via `last`/`prev`). Travel: T4 and T6 kept, by the user's decision. Relaxing T4 would allow two bookings per route, and two lists can't pair a waiver with its booking (a cross-list compare); doing it properly needs one slice per booking. In the paper runs only one route got a second booking (unconstrained) and no booking a second waiver.
- [x] **telecom_line, `users_line`:** bring the customer's phone number into the line's slice
      and compare it as registers, or document it as a cross-slice gap.
      (2026-12-05) Done: `list user_phone : String[1]`, relayed by the mapper (`user_phone_shown`) to the lines of a customer found by phone; `UsersLineShown` is `phone in user_phone` on `line_shown`; T5-T7 and T8 read it in the formula. telecom_customer: below.
- [x] **sasquatch_findings:** check the largest number of fractures and deficiencies in the 43
      cases, and size `broken` and `deficient` from that. (2026-12-05: at most 1 fracture and 2
      deficiencies, within `String[2]` / `String[3]`; the mapper now reports each finding once.)
- [x] **Sync `policies/` with `paper-setups/`** for `cabin_flight`, `cabin_bomb` and
      `telecom_line` before editing, so the fixes land on the version actually used.
      (2026-12-05) Done before the edits.

- [x] **telecom_customer, `users_line_shown`:** was decided by the mapper comparing the
      line's phone_number with the lookup number. (2026-12-05) Done as telecom_line: the
      lookup number is relayed as the one-slot list `user_phone` (first lookup only), each
      shown line arrives as `customer_line_shown(local phone)`, and `UsersLineShown` is
      `phone in user_phone or not ?user_phone`. Same verdicts on the 3,420 telecom traces.

**Replay check (2026-12-05):** the re-encoded policies refuse exactly the same steps as the
paper's on all recorded paper traces: cabin-safety 1,512, airline 1,500, telecom 3,420,
operations 1,128. Error codes differ where a call's well_formed moved into the formula
(E_NOT_WELL_FORMED / E_UNBOUND_USE → E_NO_COMPLETION): cabin 14 traces, airline 8,
telecom 101.

- [x] **airline_reservation, route locals (7a):** search results as per-flight events with
      `↓origin` / `↓destination`, read by `update_reservation_flights`; drop `routes`,
      `judged`, `start`, `end`, `dest1`-`dest4` from the mapper. Or list it as a gap.
      (2026-12-13) Listed as a gap, by the user's decision (section 7, Resolution).
- [x] **cabin_passenger, `level` (7b):** letters per level on `misconduct_classified`, the
      latest read with S; drop `Mapper.level`.
      (2026-12-13) Done.
- [x] **operations price and route facts (7b):** refuse a second write, or letters with S.
      (2026-12-13) Neither: the mapper offers the first value, and routes are keyed by exact
      city names, so they can't get two answers (section 7, Resolution).
- [x] **operations_travel `_flag_slice` (7c):** route a flag with an unknown booking by an
      id in the call, or refuse it, not by `last_route`.
      (2026-12-13) Done: the guard routes to the only open sequence, or asks.
- [x] **telecom transfer (7c):** make the transfer's line-side check and the refuel and
      roaming checks treat "no phone lookup" the same way.
      (2026-12-13) Done: the transfer reaches every shown line, and the policy decides.
- [x] **airline statuses (7c):** note that a replayed status is out of order, or emit it
      in a status sequence the reservation reads.
      (2026-12-13) Kept, documented, and enforced by `tests/test_airline_status_reads.py`.

### Tool (`src/`)

- [x] Add `last(l)` for lists: in each table entry (q, B), substitute the last filled slot's
      variable. Cover it in the extendability, move and explanation queries.
      (2026-12-05) Done in F3 (`last`, `prev`, `len`, `?L`).
- [ ] Add an offline fan-out check. For each policy that receives fanned-out events, build the
      extendability table again with those event names removed, and check that each full entry
      implies the matching reduced entry. Warn when the check fails.
- [ ] Optional: compile policies over the same id (sneaky-sasquatch) as one product policy
      (union of letters and registers, with the guards of shared events conjoined), so the
      paper's theorem applies directly.

### Paper

- [ ] State the merge lemma and the private-witness condition. Say that without it, the
      guarantee holds per slice only.
- [ ] Relax "never its identifier" (`4_technical.tex:27`): id components may be read as
      registers that are always set.
- [ ] Describe lists' `last(l)` read and the bound k, and what happens on overflow from a tool
      result.
- [ ] Mention that some facts are read from the user's request by the mapper.
- [ ] List T4 and T6 (operations_travel) as encoding restrictions: one booking per route,
      one waiver request per booking. (H5 was dropped.)

- [ ] Paper audit (2026-12-13), wrong for both policy versions: sasquatch lists are not all
      length 3 (`broken` is `String[2]`); "Rules That Cannot Be Encoded" lists only the
      cancellation reason (also: certificate amount, declined refuel, lead time 7/unknown,
      rating exactly 4.0, taxi phase); the Compilation paragraph describes columns
      `tab:compile` doesn't have; `tab:mantra-policies` MONA/Tables columns are `--`;
      k_max for airline_user is 3, not 4.
- [ ] If the paper switches to the working-tree policies: update the appendix examples (airline
      bags, telecom `users_line`, cabin `level`, operations `HighValueOrder`), the register
      counts (cabin 16, operations 16 + 1 list), |Q| and `tab:compile`.

### Open questions

- [x] What is the largest number of bag updates and flight changes per reservation across the
      50 airline tasks? That number sets k. Alternatively, argue k from the domain.
      (2026-12-05) At most 2 bag updates and 3 flight changes per reservation over the 50 tasks' ground truth and the 1,500 paper runs (`bench/update_counts.py`).
- [ ] Do the older policy sets (telecom v3/v4, DynaGuard and AgentSpec rules) need the same
      review?
