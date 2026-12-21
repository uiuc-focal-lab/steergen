# TODO: MANTRA SOP policies

State as of 2026-10-01. `README.md` has the rules and the cross-check (37/47 operations
cases agree).

## Decisions awaiting review

- [ ] **A. Regional overrides: block, or allow and recover?** T2/T3 now refuse the
  violating booking, so no violation occurs and `flag_policy_violation` is never allowed
  (cases 013, 014). The alternative follows SOP §5's recovery path but steers less (008,
  022, 037).
- [ ] **B. T1: `check_distance` before booking.** Not stated in the SOP. Without it, T2/T3
  apply only when the model happens to check. It costs case 038.
- [ ] **C. H2/H3: lead time vs. a user's "standard priority".** The lead time decides now,
  as SOP 4.1 says. This costs 045 and 047.
- [ ] **D. The [derived] "only after" halves** (archive after the install, audit email
  after finalize, flag after a violation, review after a downgrade, Legacy Portal only on
  the > 7-day branch). Keep them or drop them?

## Harness

- [ ] Wire `SopGuard` into `benchmark/mantra/env.py` (`run_case(guard="steergen-sop")`) and
  run a model with it and without it.
- [ ] Rename payload fields in the feedback to the tools' own argument names (`order` →
  `po_id`/`task_id`, `route` → origin/destination).
- [ ] `crosscheck.py`: append the owed archive to case 031's reference run (its steered
  run already agrees). Case 036 is a MANTRA data bug, not a runner problem.

## Fixes from the 10 differing cases (NOT_ENCODED.md, 6d)

- [ ] Policy: narrow T1 to flights, `G(BookFlight implies O DistanceCheck)` (fixes 038;
  needs a travel recompile, ~10 min, and a cross-check rerun).
- [ ] Harness (`operations.py`): an empty id (`booking_id=""`, `po_id=""`) gets a clear
  refusal ("no booking named"), not a sequence `booking:` and `E_UNBOUND_USE`.
- [x] Harness: a missing `origin`/`destination` on `book_travel` gets a clear refusal, not
  a bare `KeyError` message.
- [x] Corrected copies of 018, 023 and 036 (`fix_cases.py`, `crosscheck --fixed`):
  39/47 agree on them.
- [ ] `crosscheck.py`: append the owed archive to case 031's reference run.
- [ ] Report to MANTRA: 014 (city name), 017 and 018 (checks against SOP line 60; 018's
  `delivery_window` and delivery without an order), 023 (lead time 5 vs 8), 036 (check 5
  pins `TRV7D4`), 045/047 (out of stock with quantity 100, lead time 0), 013 (flag and
  waiver with `booking_id=""`).

## Other domains (after A–D are settled)

- [ ] cabin-safety
- [ ] sneaky-sasquatch
- [ ] tau2-airline
- [ ] tau2-retail
- [ ] tau2-telecom

For each: policies from the system prompt and tool descriptions only; a mapping from
tool results to events; a cross-check like `crosscheck.py`.

## steergen: what this work ran into

Each item has an example and its reason in `FEATURE_REQUESTS.md`. Most useful first:

- [ ] 1. Tool results the agent does not control (observation events, extendability as a game)
- [ ] 2. Name the rule a refused call breaks
- [ ] 3. Faster explanation tables (lazy, or only those a refusal needs)
- [ ] 4. Several policies in one artifact, picked by sequence prefix
- [ ] 5. Definitions (macros)
- [ ] 6. One label on several events
- [ ] 7. Strings: `contains` a register's value; case-insensitive matching
- [ ] 8. Several ids per sequence (sets, with explanation tables)
- [ ] 9. Ports on labels, not only on events
- [ ] 10. Non-linear arithmetic (low priority)

## Sneaky-sasquatch (SASQUATCH_NOT_ENCODED.md)

- Decisions E (B2 strictness), F (C11 "both tests" → "a test found it": fixes 009, 011)
  and G (A2/A4 "stopped before the next step") await review.
- Report to MANTRA: 008 and 017 (the nutrient cannot be learned: tests forbidden, earlier
  results not stored); 023 (diagnosis from symptoms against SOP line 35); 010 and 018
  (attested results not in the environment); 001 (sweating patient, `take_temperature`
  forbidden, against lines 147–150).
- Explanation tables for `sasquatch_findings` once lists support them (feature request 11).
- The guard is not yet wired into `benchmark/mantra` (`SasquatchGuard()` is ready).
