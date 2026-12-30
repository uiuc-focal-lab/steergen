# MANTRA in steergen

[MANTRA](https://huggingface.co/datasets/mantra-anon/MANTRA) (Anand, Chatzi, Raha, Schmuck,
arXiv 2605.06334, data CC BY 4.0) scores a tool-using agent against machine-checkable
properties of a long procedure manual. It has 285 cases in six domains: operations,
cabin-safety, sneaky-sasquatch, and tau2-bench airline, retail and telecom. Each case lists
checks over the recorded trace of tool calls `[(tool_name, args)]`. The checks are typed AST
nodes: `call`, `no_call`, `or`, `after`, `before`, `follows` and `precedes`. MANTRA scores
them with a deterministic evaluator (`src/mantra/checks/evaluator.py`).

This folder translates every case into a steergen policy. It then checks the translation
against MANTRA's own evaluator.

| File | Contents |
|---|---|
| `translate.py` | Case → policy text, and tool call → event. |
| `check.py` | Compiles every case, generates traces, and compares steergen with MANTRA check by check, per case and through the live monitor. |
| `mantra_oracle.py` | Runs MANTRA's evaluator in a child process. MANTRA's package is also named `src`. |
| `lift.py` | The lifted translation: an identifier several calls share becomes a register. |
| `lift_check.py` | Checks the lifted policies against MANTRA on grounded traces, under renaming, and counts where they are stricter. |
| `samples/` | Four generated policies. |

MANTRA itself is not vendored. `check.py` expects a checkout at `data/MANTRA` (gitignored):

```bash
git clone https://huggingface.co/datasets/mantra-anon/MANTRA data/MANTRA
python -m examples.mantra.check                      # all 285 cases, about 30 s
python -m examples.mantra.check --domain none --synthetic 300   # random checks only
python -m examples.mantra.check --samples out/mantra/policies   # write every policy
```

## The translation

**Atoms become labels.** An atom is a tool name plus a partial argument map. MANTRA matches
it with `_match_step`: same tool, and `args.get(k) == v` for every listed key, other keys
ignored. Each distinct atom of a case becomes one label on that tool's event:

```text
// assign_warehouse_picker(item_id='HW-003', quantity=1)
eventLabel AssignWarehousePicker[] matches assign_warehouse_picker
  when has_item_id and item_id == "HW-003" and has_quantity and quantity == 1
```

Every argument a check compares becomes a local of the event, plus a `has_<k>` flag. The
harness (`Case.locals_for`) sets them so that `has_k and k == c` holds exactly when Python's
`args.get(k) == c` does:
- a missing key never matches;
- `True == 1 == 1.0`, so `1` matches a `True` constant and `2.0` matches `2`;
- `5 != "5"`, so a string never matches a number;
- lists and dicts never match, because every constant is a string, an int or a bool.

The sort of each local comes from the constants it is compared with.

**Checks become conjuncts.** In the table, U is the anchor and T is the atom. steergen reads
the word `e₀ … eₙ₋₁ {End}`. No label holds at `End`, so `F`/`G` over that extra position
change nothing, and a strong `X` from the last call lands on `End`.

| MANTRA check | Evaluator's condition | steergen |
|---|---|---|
| `CALL T` | some step matches T | `F T` |
| `NO_CALL T` | no step matches T | `G not T` |
| `A OR B` (operands `call`, `no_call` or nested `or`) | either holds | `(φ_A) or (φ_B)` |
| `CALL T AFTER U` | every T at `j` has a U at some `i ≤ j`; vacuous without T | `G(T implies O U)` |
| `NO_CALL T AFTER U` | no T strictly after the first U; the anchor's own step does not count | `G(T implies not Y O U)` |
| `CALL T BEFORE U` | every T at or before the first U; vacuous without T or U | `G(T implies not Y O U)` |
| `NO_CALL T BEFORE U` | no T strictly before the first U; vacuous without U | `G((T and not O U) implies G not U)` |
| `T FOLLOWS U` | some T strictly after the first U; both must occur | `F(U and X F T)` |
| `T PRECEDES U` | some T strictly before the last U; both must occur | `F(T and X F U)` |

Two MANTRA rows coincide: "no T after U" and "every T before U" are both "no T strictly
after the first U". Taken together, `NO_CALL X BEFORE X(args)` and `NO_CALL X AFTER
X(args)` are MANTRA's "exactly one call" idiom.

**Events.** Every tool in the domain's registry is an event, including tools no check
mentions, so calling them stays legal. Such a tool is declared on one line with no label
(`W_EVENT_WITHOUT_LABEL`): its letter is empty, which is exactly what an unread label gave.
These declarations come first, in a marked block. The policy proper follows as one
contiguous section: registers, then each constrained tool's event with its labels, then the
formula. A header comment names the constrained tools.
A policy has no registers: all of MANTRA's arguments are constants fixed when the case was
generated.

## Results

`python -m examples.mantra.check`, seed 0, 300 random traces per case plus a shortest
accepted trace and its mutations:

| Domain | Cases | Checks | Labels (max) | States (max) | Compile (s) | Traces | Passing | Mismatched checks | Mismatched verdicts | Monitor replays | Monitor mismatches | Cases with obligations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cabin-safety | 63 | 180 | 8 | 25 | 8.9 | 20,916 | 5,952 | 0 | 0 | 2,575 | 0 | 62 |
| operations | 47 | 276 | 9 | 17 | 3.8 | 15,604 | 1,722 | 0 | 0 | 1,922 | 0 | 47 |
| sneaky-sasquatch | 43 | 266 | 14 | 12 | 3.9 | 14,276 | 1,185 | 0 | 0 | 1,756 | 0 | 42 |
| tau2-airline | 44 | 203 | 9 | 85 | 2.4 | 14,608 | 2,849 | 0 | 0 | 1,799 | 0 | 36 |
| tau2-retail | 57 | 273 | 13 | 40 | 3.6 | 18,924 | 2,340 | 0 | 0 | 2,333 | 0 | 54 |
| tau2-telecom | 31 | 85 | 5 | 8 | 1.1 | 10,292 | 2,058 | 0 | 0 | 1,265 | 0 | 26 |
| **all** | **285** | **1,283** | 14 | 85 | 23.7 | **94,620** | 16,106 | **0** | **0** | **11,650** | **0** | **267** |

- **Mismatched checks** compares each check's own automaton with MANTRA's verdict for that
  check.
- **Mismatched verdicts** compares the whole policy with MANTRA's pass/fail for the case.
- **Monitor replays** feeds the trace through the exact monitor, one sequence id per trace
  ending in a local End. The monitor accepts every call and the End exactly when MANTRA
  passes the trace.
- **Cases with obligations** have at least one `call`, `follows` or `precedes`: something
  that must still happen. For AgentC this was zero, since every AgentC rule was pure safety.
  Here 267 of 285 cases need the monitor's "can this still be completed" stage.
- **Early rejections.** Of the monitor's 9,606 rejections, 5,538 (58%) come at a call rather
  than at the End. After such a call, no continuation passes MANTRA's checks. Two examples:
  - calling a forbidden tool;
  - repeating a call that must happen exactly once.

**Real cases leave some kinds untested.** Every same-tool anchor/atom pair in the data is
the "exactly once" idiom. So on the real cases, `O U` versus `Y O U` in `CALL T AFTER U`,
and `X F` versus `F` in `follows`/`precedes`, never make a difference.
`--synthetic 300` fills that gap: random cases over three tools that share argument names,
with overlapping anchors and atoms. Across 99,476 synthetic traces there are 0 mismatches.

**Fault injection.** I changed the translation on purpose four ways, and the comparison
caught every change that alters meaning:

| Mutation | Result |
|---|---|
| `after/CALL` made strict (`O` → `Y O`) | 3,459 check mismatches |
| `follows` without `X` | 3,167 mismatches |
| `precedes` without `X` | 2,715 mismatches |
| `follows` reversed | 132 mismatches, on real cases alone |
| `G not U` → `X G not U` in `before/NO_CALL` | no mismatches; the two are equivalent, since `not O U` already excludes U at that step |

## Findings about MANTRA's data

- **operations/case_018:** check 5 is `CALL set_delivery_options(delivery_window='Evening
  (6 PM - 9 PM)', …)`. `set_delivery_options` has no `delivery_window` parameter, and the
  Python function has no `**kwargs`. So the one call that satisfies the check fails as a
  tool call.
- **tau2-airline/case_035:** `NO_CALL send_certificate(amount='')`, where `amount: int`. No
  integer equals `''`, so the check can never fail. It was probably meant to forbid
  `send_certificate` altogether.
- **Integer parameters with string constants:** there is one such constant (the airline
  case above). A type-correct call never matches one, because Python's `5 != "5"`.

## Lifting identifiers to registers

`translate.py` is faithful, so none of its policies has a register. `lift.py` abstracts
one kind of constant back into a variable: an identifier that several calls share. For
example, "close report CSR-2026-0417 after processing report CSR-2026-0417" becomes "close
the report you processed".

A constant is lifted when all three hold:
- it is a non-empty string;
- it is pinned on at least two (tool, key) pairs;
- no atom pins any of those pairs to another value.

Numbers and `""` are left alone, because they coincide by accident, such as
`nonfree_baggages=1` and `total_baggages=1`. So is a pair pinned to two values, such as
`search_direct_flight.origin`, which is "Boston" outbound and "Cancun" on the way back.

The pairs of one constant share a write-once register `r`. Each of those tools gets the
port `↓r`, and its `has_k and k == c` conditions drop out:

```text
register bill_id : String     // get_details_by_id.id, send_payment_request.bill_id
event get_details_by_id[↓bill_id]()
event send_payment_request[↓bill_id](local customer_id : String, ...)
eventLabel GetDetailsById[↓bill_id] matches get_details_by_id when true
...
F(GetDetailsById[↓bill_id] and X F SendPaymentRequest_1[↓bill_id])
```

A port constrains every call of its event. The first call binds `r`, and each later call
must offer the same value. A call without the argument has no value for the port and is
rejected. So the lifted policy says: within one sequence, the calls that name this entity
name the same one, and the checks hold of it.

`python -m examples.mantra.lift_check`, seed 0, 300 random traces per case. 86 of the 285
cases have a register (100 registers in total), and compiling all of them takes 2 s:

| Domain | Cases | Registers | States (max) | Traces | Grounded | Renamed | Other: both pass | Both fail | Stricter | Looser |
|---|---|---|---|---|---|---|---|---|---|---|
| cabin-safety | 24 | 24 | 25 | 7,968 | 1,732 | 1,732 | 0 | 5,263 | 858 | 115 |
| operations | 12 | 17 | 9 | 3,984 | 1,038 | 1,038 | 0 | 2,774 | 153 | 19 |
| sneaky-sasquatch | 19 | 20 | 12 | 6,308 | 1,474 | 1,474 | 0 | 4,719 | 108 | 7 |
| tau2-airline | 8 | 11 | 85 | 2,656 | 822 | 822 | 0 | 1,802 | 31 | 1 |
| tau2-retail | 15 | 16 | 40 | 4,980 | 1,793 | 1,793 | 0 | 3,087 | 98 | 2 |
| tau2-telecom | 8 | 12 | 8 | 2,656 | 570 | 570 | 0 | 1,976 | 102 | 8 |
| **all** | **86** | **100** | 85 | **28,552** | **7,429** | **7,429** | 0 | 19,621 | 1,350 | 152 |

- **Grounded** traces carry the grounded constant in every lifted argument. On all of them
  the lifted verdict equals MANTRA's.
- **Renamed** copies of the grounded traces replace each constant with another value.
  Every lifted verdict is unchanged.
- **Stricter** traces are ones MANTRA passes and the lift rejects. 971 of them mix two
  values of one register (`E_REBIND_CONFLICT`). 368 omit a lifted argument (the port has
  no field). 11 are refused early, because the binding already made the checks
  unsatisfiable.
- **Looser** traces are ones MANTRA fails and the lift passes. Every one of the 152 uses a
  single other value per register, and passes MANTRA once renamed back to the constant. So
  each is a passing run about a different report or bill.

**A limit of event-level ports.** A port binds every call of its tool. That fits
`close_hazard_report`, but it over-constrains a generic lookup: after
`get_details_by_id(id=BILL-…)`, a later `get_details_by_id(id=CUST-…)` in the same
sequence is rejected. The language cannot say "only the calls that name a bill". Doing so
would need a port on a label rather than on an event.

## What this shows about the language

MANTRA's checks are grounded: their arguments are constants of the case, so the policies
need no registers and the fit is exact. The only harness conventions are the typed fields
plus `has_<k>` flags. What MANTRA's checks never do is relate a call's arguments to an
*earlier* call's arguments ("the destination was checked before the transfer"); benchmarks
that do need more than write-once registers when a sequence uses several such values.
