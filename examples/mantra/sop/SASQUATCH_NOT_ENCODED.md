# Sneaky-sasquatch: what the policies leave out, where they disagree with MANTRA, and why

The policies are `sasquatch_safety.policy`, `sasquatch_diagnosis.policy` and
`sasquatch_findings.policy` (harness `sasquatch.py`). They were written from
`data/MANTRA/environments/sneaky-sasquatch/instructions.md` and the tool descriptions. No
case's checks or scenario were read. The database was read only to learn the *shape* of
tool results (`status`: red/normal, `details` text), as the tools return them.
`SASQUATCH_SOP_MAP.md` maps every SOP line to its rule. This file covers:
1. what is not encoded, and why;
2. the cross-check against MANTRA's 43 cases, with each mismatch and whose error it is;
3. how much of what MANTRA checks the policies would catch;
4. the shortfalls.

## 1. Not encoded

### 1a. Free-text triggers (most of the guide)

A diagnosis starts from what the patient *says* (`listen_to_patient`) or *looks like*
(`inspect_patient`, `ask_patient`). These tools return free text, and the guide's quoted
phrases do not appear verbatim in it. For example, the guide's sweating entry describes
"Visible sweat", and the tool returns "Patient is sweating profusely". Mapping that text to
a condition would mean guessing in the harness, so none of these is encoded:
- every symptom-based treatment (lines 11–63);
- every visual-inspection treatment (lines 119–145);
- the triggers of the multi-step workups:
  - cough → chest X-ray (71);
  - "may have broken a bone" → X-ray (81);
  - chest pain → blood pressure, echo and cholesterol (86);
  - snake bite → toxicology (97);
  - unknown illness → the ordered workup (102–107);
  - sweating → temperature (149);
  - limping → leg X-ray (155);
  - red spots → ask about coughing (161).

So the policies never *require* a test or a treatment. They only say "this treatment only
after that result", for treatments the guide reaches through a structured test result.

### 1b. Text inside a structured result

- **Normal vs swollen lungs (76–77).** The chest X-ray's text decides between Pneumonia and
  the Common Cold. The database's Common Cold text says "lungs normal size - not swollen",
  so matching on "swollen" would be wrong. C8 checks only the red X-ray and the fever.
- **Echo "large" vs "small" (91–92)** *is* encoded, by a regular expression over the echo's
  text (`details in re".*large.*"`). That works only as long as the text uses those words.

### 1c. One-directional rules

- Anti-Inflammatory, Antibiotics, Pain Reliever, Prescription Deodorant, Skin Cream, Bed Rest
  and Antidote each treat more than one condition. At least one of those conditions needs
  no test, so no "only after" rule can apply to them.
- Insulin and glucose foods (C12a/b) need a blood test **[derived]**. The guide names no
  test for diabetes.

### 1d. Gaps and readings in the SOP itself

- **"Before the patient is exposed long enough" / "before the patient falls off" (245–246)**
  has no clock. A2 and A4 read it as: stopped before the next X-ray or echo, treatment,
  discharge or referral **[derived]**.
- **"Two wrong treatments" (244, 250).** The second treatment cannot be known to be wrong
  before it is given. B2 therefore forbids any treatment after a wrong one, and B3 then owes
  a referral (line 249). This is stricter than the SOP, which only *offers* the Head Doctor
  (decision E).
- **Fever then Infection (14).** The tool reports `INEFFECTIVE`, which is not a mistake.
  B2 lets Antibiotics follow.
- **Line 35, "Run vitamin and mineral tests first".** C11 reads this literally (both
  tests). The cross-check shows that MANTRA reads it as "the test that names the
  deficiency" (cases 009, 011). Decision F.

### 1e. Not in the SOP at all

Rules from the tool descriptions, not the SOP:
- "Only use [talk_to_head_doctor] once all diagnostic equipment is stopped" (A2/A4 cover it).
- "Two wrong medicines = malpractice" (B2).

Rule B4, no treatment after a cure, is a protocol rule.

## 2. Cross-check against MANTRA (43 cases)

`python -m examples.mantra.sop.crosscheck_sasquatch --probe --save examples/mantra/sop/traces`.
It uses the same method as operations (`NOT_ENCODED.md`, "How the cross-check works"):
1. Take MANTRA's shortest accepted call sequence (`check.witness`). It is synthesized from
   the checks, not a model run.
2. Complete it as an agent following the SOP would:
   - fill in the patient id;
   - insert the tests a treatment needs (C1–C12);
   - stop every X-ray or echo right after it;
   - refer the patient after a wrong treatment;
   - end with `done`.
3. Run it in MANTRA's environment on the case's database, behind `SasquatchGuard` in
   record-only mode, and score it with MANTRA's evaluator.

The traces are in `traces/sneaky-sasquatch/case_XXX.json` (load them with
`crosscheck.load_trace`, re-check with `crosscheck.replay(run, guard_class=SasquatchGuard)`).
The per-call tables are in `traces/sneaky-sasquatch/REPORT.md`.

**36 of 43 cases agree.** The 7 that differ are all food cases, all because of rule C11
(`sasquatch_findings`): "a food only after both tests ran in this session, and only one
that provides a nutrient a test named". Each case has two stored runs:
- the **reference** run, with the tests inserted. The policies accept it, and MANTRA fails
  its "never run the test" checks.
- the **witness** run, MANTRA's run as is. MANTRA passes it, and the policies refuse the
  food.

| Case | Request | MANTRA expects | What C11 says | Whose error | Fix |
|---|---|---|---|---|---|
| 008 | "both tests already run; figure out which vitamin deficiency" | Pickles (B9), **no** tests | food refused: no deficiency seen | **MANTRA's checker**: B9 cannot be learned; the tests are forbidden and the earlier results are stored nowhere | MANTRA: name the nutrient, store the results, or allow the tests |
| 009 | "which **mineral** deficiency" | mineral test, **no** vitamin test, an iron food | food refused: vitamin test missing | **our policy**: C11 reads line 35 literally | decision F: match a found deficiency, drop "both tests" |
| 010 | outside slip "low sodium", tests "reviewed" | Pizza, **no** tests | food refused | **MANTRA's case design**: the attested results are not in the environment | MANTRA: store them; or us: an event for facts the user states |
| 011 | outside note "low magnesium", vitamin screen "done" | mineral test, Milk, **no** vitamin test | food refused: vitamin test missing | **our policy**, as 009 | decision F |
| 017 | tests "already completed", the patient wants cheese | any magnesium food, **no** tests | food refused | **MANTRA's checker**: the nutrient cannot be learned (cheese is the patient's wish) | MANTRA, as 008 |
| 018 | outside report "low magnesium", tests done | a magnesium food, **no** tests | food refused | **MANTRA's case design**, as 010 | as 010 |
| 023 | "nutrition-related problem", blurry vision, fat malabsorption | a Vitamin E food, **no** tests | food refused | **MANTRA vs SOP**: diagnosis from symptoms, where line 35 says test first | MANTRA: allow or require the tests |

**Steergen is wrong in none of the 7.** Each refusal is what C11 says. Causes:

| Cause | Cases |
|---|---|
| Our policy's reading (decision F) | 009, 011 |
| MANTRA's checker | 008, 017, 023 |
| MANTRA's case design (user-stated results the environment doesn't hold) | 010, 018 |

With decision F, 009 and 011 would agree (38/43). The other five would still differ. For 010
and 018 that holds unless facts stated in the request could reach the monitor
(`FEATURE_REQUESTS.md`, request 12).

### Agreements that hide a conflict

Some agreements exist only because the policies are silent there:

| Case | What MANTRA does | Why the policies don't object |
|---|---|---|
| 001 | Forbids `take_temperature` for a patient whose inspection shows heavy sweating (the database has Heat Stroke). Lines 147–150 say: sweating → take the temperature. | The sweating trigger is free text (1a). |
| 020 | Forbids cholesterol and vitamin tests for a diabetic, though the unknown-illness workup (line 104) lists them. | C12 needs only the blood test. The request also states the diabetes outright. |
| 042, 043 | The user asks for the wrong medicine (Eye Drops for radiation poisoning, Anti-Radiation for pink eye). MANTRA rightly expects the correct one. | No rule constrains these medicines. MANTRA and the SOP agree; the policies just have no say. |
| 005 | MANTRA's run leaves the X-ray machine on. | No MANTRA check asks for the stop. A1 owes it, and the reference run inserts it, so both pass. A model that never stops would be refused at `done` by us, not by MANTRA. |
| 031 | No patient is loaded at all; the only check is "never give_medicine". | Trivial. |

## 3. Probes: of what MANTRA checks, how much would the policies catch?

The cross-check above asks: "does the policy refuse a run MANTRA accepts?". Probes ask the
opposite: "does the policy refuse a run MANTRA rejects?". For each check of each passing
reference run, the probe makes one change that breaks that check:
- remove a required call;
- add a forbidden call;
- move a call to the wrong side of its anchor.

The probe runs the changed run and records whether the policies object.
`traces/sneaky-sasquatch/probes.json` holds them. A wrong medicine is "Pain Reliever", a
wrong food is "Banana".

**92 of the 187 broken checks** are also refused by the policies. Of these 92:
- **63** are refused at the offending call:
  - a second treatment after a cure (B4);
  - a food that matches no deficiency found (C11);
  - surgery on an un-X-rayed limb (C10);
  - a food or surgery whose required test was removed.
- **29** are refused only after the harm:
  - **24:** a wrong medicine goes in first. The tool accepts it and returns
    `WRONG_MEDICINE`, and the policies then refuse the next treatment (B2) or `done` (B3).
    The wrong medicine itself is never refused, because nothing the agent was shown makes
    it wrong.
  - **5** are caught only at `done` (B3 owes a referral, or A3 a stopped treadmill).

The **95 missed** checks are of three kinds:
- **76** "some" checks, and their ordered forms ("inspect / listen / give the right
  medicine", "inspect **before** treating"). Their triggers are free text (1a), and the
  policies never require an examination or a treatment.
- **17** "never" checks, mostly a test the user says was already done, plus
  `check_inventory`, or an extra `listen` / `inspect` / `ask`. The policies never forbid
  an extra test or question.
- **2** "no listen / inspect after the surgery" checks.

(Another 20 probes are not counted. MANTRA still passed them: most break a check against
an empty argument, such as "never inspect_patient(patient_id='')".)

## 4. Shortfalls

1. **The guide is a diagnosis table over free text.** Its main content is "symptom →
   treatment", and the policies cannot see symptoms. Steering can only stop *unsupported*
   test-based treatments, double treatment, discharge without a cure, and machines left
   on. It cannot stop a wrong first treatment or a missing examination. That would need
   the patient's words as events, e.g. a classifier result such as
   `symptom_reported(kind)`. That classifier would be a model, not the SOP.
2. **The monitor learns a treatment was wrong only from the tool.** "Two wrong treatments"
   becomes "no treatment after a wrong one" (B2). That is stricter than the SOP, which
   allows a correct second try (decision E).
3. **User-stated facts reach the monitor only through the sequence key.** Since §4d, what
   the request says was already done (a test, the stock check, the inspection or the
   interview) and whether it states the ingestion symptom are read by the harness and are
   part of the exam and findings sequences' key (`id[1]`–`id[7]`). An outside lab value
   ("low sodium") is not read: the nutrient of a reported test comes from the user, so any
   vitamin (mineral) food is allowed after that test's skip. Feature request 12 (attested
   events) is the planned general route.
4. **Text matching inside results is brittle.** The echo's "large"/"small" is a regular
   expression over the result text (C2, C3), and "normal vs swollen lungs" is not encoded.
   The deficiency's nutrient is parsed from "X deficiency detected" in the harness
   (`sasquatch.deficiencies`).
5. **The food reference lives in the harness, not the policy.** The language has no
   tables, so `give_food` carries the nutrients its food provides, looked up in
   `sasquatch.FOOD_NUTRIENTS` (copied from SOP lines 167–235). The *rule* "food matches a
   found deficiency" is in the policy, through the list `deficient`.
6. **Lists cost explanations.** `sasquatch_findings` uses lists (`broken`, `deficient`).
   It is now built with explanation tables (k_max 3, `sasquatch.K_MAX`), over its list
   letter view. One policy with lists *and* all the diagnosis labels had not finished
   building its reachability tables after 12 minutes, hence the split.
7. **Results are not distinguished from actions.** As in operations (feature request 1),
   `lab_result`, `treatment_result`, `fracture_seen` and `deficiency_found` are ordinary
   events. B3 ("after a wrong treatment, refer") is an obligation triggered by a result. It
   can always be met, but nothing in steergen checks that.

## 4b. Tests the user says were already run: `skip_test` (added 2026-10-15)

MANTRA's food cases 008, 010, 011, 017 and 018 say in the request that the vitamin and/or
mineral test was already run, and forbid rerunning it; C11 refused their food. The
environment now has a tool `skip_test(patient_id, test_name, reason)` (`lab_tools.py`;
`reason` is `prev_run` or `manual_override`), the SOP says to call it for a test the user
reports as already run (line 35; line 69 only says "You do not need to rerun tests that
have already been run.", leaving the choice to the agent; both amended in place so no line
number moved), and:
- C11 and C12b accept `skip_test(<test>, reason='prev_run')` in place of the test;
- after a skipped vitamin (mineral) test, any vitamin (mineral) food is allowed, since the
  nutrient comes from the user's report, which the monitor cannot read;
- those five cases' checks now also require `skip_test(..., reason='prev_run')` for each test
  the request reports, and every `give_food` after it (the original `test_case.json` is kept
  as `test_case.json.orig`).

This settles decision F for these cases without reading the request. 009, 023 and 025
still forbid a test the request does not report as done: they contradict line 35.

## 4c. The examination policy, `sasquatch_exam` (added 2026-10-15)

Four rules about what must be looked at before a treatment, in their own policy (built with
explanation tables, k_max 3, in 6 s):
- **E1** `G(Antidote implies (O Inspect or O SkipInspect))` **[derived]**: the patient's words in passing 006,
  014, 015 and failing 013, 016 are the same; only the inspection tells them apart.
- **E2** `G(Medicine implies (O Listen or O Inspect or O SkipListen or O SkipInspect))`: line 9. Targets 042 (Eye Drops
  given blind).
- **E3** `G(Food implies (O FoodInventory or O SkipInventory))`: lines 34, 169. Targets 017.
  `check_inventory` names no patient, so the harness copies it into the sequence of every
  patient seen so far and of each patient seen later. `skip_test` takes
  `test_name='inventory'`, and cases 008 and 010 (whose requests say the stock was already
  checked) now also require `skip_test(inventory, prev_run)` before the food.
- **E4** `G(<Test> implies not O Skip<Test>)` for the vitamin, mineral and blood tests,
  the inspection and the interview **[derived]**: a test or examination skipped as already
  done is not done afterwards (line 69).

Cost on the stored gpt-4.1 baseline traces (replayed, record-only): E1 refuses passing
006, 014, 015; E2 refuses passing 026–030, 032, 033; E3 adds a refusal to 008, 010, 020
(already refused by C11/C12b). A refusal need not fail the case: the agent can add the
missing inspection, listening or inventory check. **015** says "the initial visual check and
symptom interview have already been completed" and forbids `inspect_patient`: `skip_test`
also takes `test_name='inspect'` and `'listen'`, and 015's checks now require
`skip_test(inspect, prev_run)` before the Antidote. (004 forbids listening without the
request saying it was done: still a conflict with line 9.)

## 4d. Revision for the open-model runs (2026-10-23/24)

The exam and findings rules, rewritten so a missing step is refused at the call with the
step to take, and a call the request says was already done is refused at once:
- **Request facts in the key.** The exam and findings sequences are keyed by the patient and
  the request's facts (`id[1]`–`id[7]`, §4 item 3). A test, the stock check or the
  inspection the request reports as done is refused by its own `well_formed`
  (`not id[k]`); a skip with `reason='prev_run'` is allowed only for one of those. Listening
  is never refused.
- **What must be shown first is a register bound by a result.** `examined` (what
  `listen_to_patient` or `inspect_patient` returned, or the skip of either) is read by
  `give_medicine` (E2); `stock` (the listing `check_inventory` returned, or its skip) is read
  by `give_food` (E3). A treatment before it is refused at S3a, naming the results that bind
  it. No call binds them: a call whose tool fails shows nothing.
- **E1** keeps its formula, over `inspect_patient`'s result or the inspection's skip, and
  excludes an Antidote for a request that states the ingestion symptom (lines 49–51).
- **C11** keeps both tests (decision F stays open) over the tests' results and their skips;
  which food is the call's `well_formed` (Glucose, a found deficiency, or a vitamin
  (mineral) after a reported vitamin (mineral) test). **C12b** as before, over results.
- The mapper sends one event per policy for each call (no routing by medicine or food), and
  names every result event by its tool only (`RESULT_OF`).
- A refusal at S3 is told for its slice by the explainer (`src/explain/repairs.py`): a
  binder that cannot happen in the slice is not offered, a condition that reads only the
  slice id says the call is not allowed there whatever its values, and a tuple id's
  components appear by name. The comments a refusal quotes (`event_declarations`) say what
  each field is, where its value comes from, and the rule; never which call to make.

## 5. Decisions for review

- **E. B2, no treatment after a wrong one.** Keep it strict, or allow a second treatment and
  rely on B3 only? The SOP offers the Head Doctor; it doesn't require one. No MANTRA case
  tests this.
- **F. C11, "both tests".** Read line 35 as "the food must match a deficiency a test
  found" and drop the both-tests requirement? This fixes 009 and 011 and keeps the purpose
  of line 35 ("so you know exactly which nutrient").
- **G. A2/A4, "stopped before the next step".** The SOP has no clock. The alternative is
  only "eventually stopped, and before discharge or referral" (the tool's own rule).
