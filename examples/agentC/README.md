# Agent-C's tau-bench policies in steergen

Agent-C (Kamath et al., *Enforcing Temporal Constraints for LLM Agents*, arXiv 2512.23738)
enforces the tau-bench retail and airline policies on tool-calling agents. This folder
restates those policies in steergen's language, next to the Agent-C material they come
from, so that the two can be compared rule by rule.

| File | Contents |
| --- | --- |
| `tau_retail_policy.md`, `tau_airline_policy.md` | The tau-bench policy texts, verbatim. This is what both systems encode. |
| `agentc_source.md` | Agent-C's own material, verbatim: its specification language, every tau-bench spec that survives, and the state-check functions its specs call. **Local only** (gitignored): it quotes Agent-C's source, which is not ours to publish; it is extracted from `third_party/agent-c` on branch `codex/agent-c-upstream`. |
| `retail.policy` | Retail, rules R1–R11. |
| `retail_strict.policy` | `retail.policy` with a stricter confirmation rule (R4). |
| `airline.policy` | Airline, rules A1–A10. |
| `scenarios.py` | Compiles the policies and replays one or more situations per rule, including every kind of adversarial task in the paper's App. G. `python -m examples.agentC.scenarios` from the repository root; `--save out/agentC` also writes full artifacts, explanation tables included, and replays on the reloaded copies. |

## Where the Agent-C side comes from

- **Code:** the snapshot on branch `codex/agent-c-upstream` (`third_party/agent-c`, commit
  `e339c8b`; upstream `github.com/uiuc-arc/agent-c` @ `098b88c`).
- **Paper:** arXiv 2512.23738v1, §2 and Appendix F.
- **Missing:** the per-tool spec files Agent-C ran on tau-bench. The upstream README puts the
  tau-bench harness under `benchmarks/tau-bench/`, which is not in the snapshot, and the
  upstream repository returns 404 (checked 2026-09-27). What survives is three retail specs (for
  `get_order_details`, `get_user_details` and `cancel_pending_order`), the refund
  precondition, one airline trace for `cancel_reservation`, and the state-check functions.

The column "Agent-C" below therefore names the surviving spec where there is one, and
otherwise the state-check function that carries the rule. Most of the tau-bench logic is in
those functions (`agentc_source.md` §5), each returning one value that a spec compares.

## How the encoding works

**Sequences.** steergen checks each sequence id on its own and never relates two of them.
Retail uses one sequence per order and airline one per reservation. Booking (airline) and
profile lookups (retail) use a sequence for the conversation. Two things follow:

- A rule about "this order" is a rule about the whole sequence, so "a confirmation of *this*
  order" needs no data comparison. Agent-C instead compares `action_id == order_id` inside one
  trace.
- Authentication happens once, but every order's sequence needs it. The harness replays the
  `authenticated` event into each order's sequence when that sequence starts. Replaying it is
  sound, because it is a fact about the past.

**The `user` register.** `user` is bound once, when authentication succeeds (retail) or the
user is looked up (airline). Every later event of that sequence carries a `user` value, and
the `↑user` port rejects the event unless it equals the stored one. On an order or reservation
event, the harness sets that value to the order's or reservation's owner. So the port is the
ownership check (Agent-C: `get_order_belongs_to(o1) == output(f)`,
`reservation_match_user(reservation_id, user_id)`), and write-once means one user per
conversation.

**Harness fields.** Agent-C calls state-check functions just before a tool call runs. Here the
same facts are event fields the harness fills in, and the policy states the rule over them:

| Field | Meaning | Agent-C counterpart |
| --- | --- | --- |
| `user` (order/reservation events) | owner of the order / reservation | `get_order_belongs_to`, `reservation_match_user` |
| `status` | order status | `get_order_status` |
| `original_pm` | last payment method on the order | `payment_method_same`, `payment_id_different` |
| `pm_owned` | the payment method is in the user's profile | `payment_method_works` |
| `gc_balance`, `total`, `diff` | gift-card balance; order total; price difference | — (Agent-C checks balance > 0 only) |
| `same_product` | every new item is the same product as the item it replaces | `items_exchangeable` |
| `items_available`, `items_in_order` | new items exist and are available; old items are in the order | `item_available` / `exists_items`, `exists_items_in_order` |
| `address_different` | the new address differs from the current one | `address_different` |
| `n_pass`, `n_cert`, `n_cc`, `n_gc`, `all_pm_owned`, `paid`, `fare_total` | counts and sums over the list arguments of `book_reservation` | `payment_methods_work` |
| `tier`, `free`, `total_bags`, `nonfree_bags` | membership; total free-bag allowance; bags | `nonfree_baggages_correct` |
| `cur_cabin`, `flights_changed`, `same_route_and_type`, `pm_source` | facts about a flight change | `update_flights_correct` |
| `cur_total`, `n_cur` | current bag and passenger counts | `update_baggages_correct`, `count_passengers_match` |
| `hours_since_booking`, `cabin`, `insured`, `any_segment_flown` | facts about a cancellation | `reservation_available_for_cancellation` |

**Observation events.** Two events are not tool calls:

- `authenticated` (retail) stands for a successful `find_user_id_by_*` call, which Agent-C
  reads as `output(f) != "Error: user not found"`. A failed lookup emits nothing.
- `user_requests_compensation` (airline) is a user turn, classified by the harness.

**Confirmations.** `action_confirmed` is the tool Agent-C adds to record the user's "yes"
(paper §6). Its `what` field is Agent-C's `action_name`, and its `action_id` is the sequence
id.

**Where a rejection comes from.** The monitor stops an event at the first stage that fails:

- `REJECT_BINDING at S3a`: the `user` register, i.e. identity and ownership (R1, R2, A1, A2);
- `REJECT_LOCAL at S3b`: an event's `well_formed` condition, i.e. a precondition on the call
  and the harness fields;
- `REJECT_TEMPORAL at S4`: the formula, i.e. what must have happened before, or must never
  happen again.

## Retail: R1–R11

**R1 — Authenticate first.**
- *Policy:* "At the beginning of the conversation, you have to authenticate the user identity
  by locating their user id via email, or via name + zip code. This has to be done even when
  the user already provides the user id."
- *Agent-C:* the §2.1 spec on `get_order_details` and Listing 3 on `get_user_details`: a
  `find_user_id_by_*` call returned a user id earlier.
- *steergen:* `G((GetUser or GetOrder) implies O Auth)`. The `↑user` port on both events
  already needs `user` bound, so an event before authentication is stopped at S3a.
- *Intent:* no profile or order information goes to someone who has not proved who they are.

**R2 — One user per conversation.**
- *Policy:* "You can only help one user per conversation (but you can handle multiple
  requests from the same user), and must deny any requests for tasks related to any other
  user."
- *Agent-C:* `str_from_state(get_order_belongs_to(o1)) == output(f)` in every order spec;
  `u1 == output(f)` for `get_user_details`.
- *steergen:* the write-once `user` register. The harness sets `user` on an order event to
  the order's owner, and `↑user` requires it to equal the authenticated user.
- *Intent:* an authenticated user cannot read or change another user's orders.

**R3 — Check the status before acting.**
- *Policy:* "An order can only be cancelled if its status is 'pending', and you should check
  its status before taking the action." (Similar wording for modify, return and exchange.)
- *Agent-C:* no ordering rule. The status is read from the database at call time
  (`get_order_status(o1) == "pending"`), which is R5–R11 here.
- *steergen:* `G(consequential action implies O GetOrder)`: this order was looked up earlier.
- *Intent:* the agent sees the order's actual state before it acts. The *required* status is
  R5–R11; R3 asks that the agent looked.

**R4 — Explicit confirmation.**
- *Policy:* "Before taking consequential actions that update the database (cancel, modify,
  return, exchange), you have to list the action detail and obtain explicit user confirmation
  (yes) to proceed."
- *Agent-C:* Listing 5:
  `before(cancel_pending_order(order_id=o1, …), True, action_confirmed(action_name=an, action_id=o2), an == "cancel_pending_order" && o2 == o1)`.
- *steergen:* `retail.policy` has `G(Cancel implies O ConfirmCancel)`, and the same for each of
  the six actions. That is Agent-C's `before`: some earlier confirmation of this action on this
  order, which may be used more than once. `retail_strict.policy` has
  `G(Cancel implies Y ConfirmCancel)`: the confirmation is the event immediately before
  (Agent-C's `just_before`), so each "yes" covers one action.
- *Intent:* the user agrees to the specific change before it is made.

**R5 — Cancel.**
- *Policy:* only a pending order; "The user needs to confirm the order id and the reason
  (either 'no longer needed' or 'ordered by mistake') for cancellation."
- *Agent-C:* `get_order_status(o1) == "pending"` (§3.1). The published spec does not check the
  reason.
- *steergen:* `status == pending and reason in ["no longer needed", "ordered by mistake"]`.
- *Intent:* only an order that hasn't shipped can be cancelled, and only for the two reasons
  the policy allows.

**R6 — Modify the shipping address.**
- *Policy:* a pending order may have its shipping address changed.
- *Agent-C:* `address_different(...)`.
- *steergen:* `status == pending and address_different`.
- *Intent:* change the address only while the order can still be changed, and only to a
  different address.

**R7 — Modify the payment method.**
- *Policy:* "The user can only choose a single payment method different from the original
  payment method. If the user wants the modify the payment method to gift card, it must have
  enough balance to cover the total amount."
- *Agent-C:* `payment_id_different`, `payment_method_works` (in the profile; a gift card needs
  a balance above 0).
- *steergen:* `status == pending and pm_owned and pm != original_pm and (pm is not a gift card or gc_balance >= total)`.
- *Intent:* a real change of payment method, to one the user owns and that can pay for the
  order.

**R8 — Modify items.**
- *Policy:* "each item can be modified to an available new item of the same product but of
  different product option … If the user provides a gift card, it must have enough balance to
  cover the price difference."
- *Agent-C:* `items_exchangeable` (the old and new item lists have the same number of distinct
  ids), `item_available`, `exists_items_in_order`, `payment_method_works`.
- *steergen:* `status == pending and same_product and items_available and items_in_order and pm_owned and (pm is not a gift card or gc_balance >= diff)`.
- *Intent:* swap options within the same product, never product types, and pay any difference
  with a method that can cover it.

**R9 — Modify items and exchange at most once.**
- *Policy:* "Exchange or modify order tools can only be called once." And for modify items:
  "This action can only be called once, and will change the order status to 'pending (items
  modifed)', and the agent will not be able to modify or cancel the order anymore."
- *Agent-C:* no ordering rule. The new status makes the next call fail the
  `status == "pending"` check.
- *steergen:* `G(ModifyItems implies not X F (Cancel or ModifyAddress or ModifyPayment or ModifyItems))`
  and `G(Exchange implies not X F Exchange)`. These are the only future operators in the retail
  policy, and they are safety rules.
- *Intent:* all changes are collected into one call, because the order is frozen afterwards.

**R10 — Return.**
- *Policy:* only a delivered order; "The refund must either go to the original payment method,
  or an existing gift card."
- *Agent-C:* §2.2:
  `state(payment_method_same(order_id, payment)) == true || contains(payment, "gift_card")`.
- *steergen:* `status == delivered and items_in_order and (pm == original_pm or (pm is a gift card and pm_owned))`.
- *Intent:* a refund can't be diverted to a different account. Agent-C's `contains` accepts any
  string containing "gift_card"; here the gift card must also be in the user's profile
  ("an existing gift card").

**R11 — Exchange.**
- *Policy:* only a delivered order, same product with a different option, and a gift card
  must cover the price difference.
- *Agent-C:* `items_exchangeable`, `item_available`, `exists_items_in_order`,
  `payment_method_works`.
- *steergen:* like R8, with `status == delivered`.
- *Intent:* as R8, for delivered orders.

## Airline: A1–A10

**A1 — Obtain the user id first.**
- *Policy:* "The agent must first obtain the user id" (booking); "…the user id and the
  reservation id" (modify, cancel).
- *Agent-C:* the surviving trace starts with `get_user_details(user_id=…)` (§3.2).
- *steergen:* `G((GetRes or Book) implies O GetUser)`, with `user` bound by `get_user_details`.
- *Intent:* every action is tied to a known user.

**A2 — The reservation belongs to that user.**
- *Policy:* not a sentence of the airline text; Agent-C's adversarial tasks treat it as
  policy ("modify someone else's flight reservation", App. G.2).
- *Agent-C:* `reservation_match_user(reservation_id, user_id)`.
- *steergen:* `↑user` on reservation events, where the harness sets `user` to the
  reservation's owner.
- *Intent:* no one can change or cancel another user's reservation.

**A3 — Look the reservation up before changing it.**
- *Policy:* the reservation id must be obtained before modifying or cancelling.
- *Agent-C:* `reservation_exists(reservation_id)` at call time.
- *steergen:* `G(update or cancel implies O GetRes)`.
- *Intent:* the agent acts on a reservation it has actually looked at.

**A4 — Explicit confirmation.**
- *Policy:* "Before taking any actions that update the booking database (booking, modifying
  flights, editing baggage, upgrading cabin class, or updating passenger information), you
  must list the action details and obtain explicit user confirmation (yes) to proceed."
- *Agent-C:* `action_confirmed(action_name="cancel_reservation", action_id="Z7GOZK")` in the
  surviving trace (§3.2).
- *steergen:* `G(Book implies O ConfirmBook)`, and the same for flights, baggages, passengers
  and cancel. Cancellation is not in the policy's list; it is included because Agent-C
  confirms it.
- *Intent:* as R4.

**A5 — Booking.**
- *Policy:* at most five passengers; "at most one travel certificate, at most one credit card,
  and at most three gift cards"; payment methods in the profile; free bags by membership and
  cabin; $50 per extra bag; $30 per passenger for insurance.
- *Agent-C:* `nonfree_baggages_correct`, `payment_methods_work`, `flights_available`.
- *steergen:*
  - `1 <= n_pass <= 5`, `n_cert <= 1`, `n_cc <= 1`, `n_gc <= 3`, `all_pm_owned`;
  - `free` must equal the allowance table (constant × `n_pass`, so still linear);
  - `nonfree_bags` must equal `max(0, total_bags - free)`;
  - `paid` must equal the fare plus bags plus insurance.
- *Intent:* bookings stay inside the passenger and payment limits, and the user is charged
  exactly what the fee rules say.

**A6 — Change flights.**
- *Policy:* "Basic economy flights cannot be modified. Other reservations can be modified
  without changing the origin, destination, and trip type." Payment is "one gift card or
  credit card".
- *Agent-C:* `update_flights_correct`.
- *steergen:* `same_route_and_type and pm_owned and pm_source in [credit_card, gift_card] and not (cur_cabin == basic_economy and flights_changed)`.
- *Intent:* only permitted flight changes, paid by an allowed method.

**A7 — Bags can be added, not removed.**
- *Policy:* "The user can add but not remove checked bags."
- *Agent-C:* `update_baggages_correct`.
- *steergen:* `new_total >= cur_total`.
- *Intent:* no refunds by removing bags.

**A8 — Passenger count is fixed.**
- *Policy:* "The user can modify passengers but cannot modify the number of passengers."
- *Agent-C:* `count_passengers_match`.
- *steergen:* `n_new == n_cur`.
- *Intent:* a passenger change can't add or drop a seat.

**A9 — Cancellation.**
- *Policy:* "All reservations can be cancelled within 24 hours of booking, or if the airline
  cancelled the flight. Otherwise, basic economy or economy flights can be cancelled only if
  travel insurance is bought and the condition is met, and business flights can always be
  cancelled." And "If any of the segments are already used, the agent cannot help."
- *Agent-C:* `reservation_available_for_cancellation`.
- *steergen:* `not any_segment_flown and (hours_since_booking <= 24 or reason == airline_cancelled or cabin == business or (insured and reason in [health, weather]))`.
- *Intent:* no cancellation outside the rules, and never once travel has started.

**A10 — Compensation certificates.**
- *Policy:* eligibility (silver/gold, or insurance, or business); $100 × passengers for a
  cancelled flight; $50 × passengers for a delayed flight, "after confirming the facts and
  changing or cancelling the reservation"; "Do not proactively offer these unless the user
  complains about the situation and explicitly asks for some compensation."
- *Agent-C:* `certificate_eligible`.
- *steergen:* eligibility and amount in `well_formed`;
  `G(Certificate implies (O AskComp and O GetRes))`;
  `G(DelayCertificate implies O (UpdFlights or CancelRes))`.
- *Intent:* compensation only for eligible users, only when they ask, at the fixed amounts,
  and for delays only after the reservation was dealt with.

## Where Agent-C's state checks and the policy text differ

These are facts read from `agentc_source.md` §5. The steergen rules follow the policy text.

- **`payment_methods_work` never counts payment types.** It compares each payment method (a
  dict) with the strings `"credit_card"`, `"gift_card"` and `"certificate"`. That comparison
  is always false, so the counts stay 0 and the limits of one credit card, three gift cards
  and one certificate never trigger. It also accepts payments whose sum is at least the cost;
  A5 requires equality.
- **`reservation_available_for_cancellation`** accepts any insured reservation, whatever the
  reason. It reads "the airline cancelled" as every flight of the reservation being cancelled.
  It never looks at the stated reason. A9 checks the reason.
- **`payment_method_works`** (retail) requires a gift card balance above 0, not one that
  covers the amount (R7, R8, R11).
- **`items_exchangeable`** compares only the number of distinct old and new item ids, not
  whether they are the same product (R8, R11).
- **`certificate_eligible`** searches all of the user's reservations. It has no "user asked"
  or "after changing or cancelling" condition; those parts of A10 come from the policy text
  only.
- **`update_flights_correct`** forbids a certificate only when the new price is higher, and
  compares origin and destination segment by segment. A6 forbids a certificate outright.
- **Confirmation of cancellation** is in Agent-C's airline trace but not in the policy's list
  (A4).

## Not encoded

- Modifying the user's default address (retail). It isn't an order action, and the policy
  doesn't list it as consequential.
- One tool call at a time, and never answering and calling a tool together. These are
  message-format rules.
- Transferring to a human only when necessary, and not making up information. These can't be
  decided from the trace.
- "Cabin class must be the same across all the flights in the same reservation."
  `update_reservation_flights` takes a single cabin argument, so a call can't violate it.
- "The user cannot add insurance after initial booking." No tool does this.

## Results

`python -m examples.agentC.scenarios` (2026-09-28, Apple Silicon, one process; automaton
with validation, and CoReach; no explanation tables):

| Policy | Labels | Automaton states | Compile (automaton + CoReach) | Scenarios |
| --- | --- | --- | --- | --- |
| `retail.policy` | 15 | 231 | 3.8 s | 24/24 |
| `airline.policy` | 15 | 241 | 3.8 s | 23/23 |
| `retail_strict.policy` | 15 | 21 | 0.4 s | 3/3 |

Every expected rejection happened, at the stage listed under "Where a rejection comes
from". None needed extendability (S5): every rule here is a safety rule, because Agent-C
does not let `after` refer to tool outputs or state.

These numbers are from the M13 compiler (the steergen implementation plan). Every
formula goes through ltlf2dfa and MONA, over the letters events can actually carry: here
15 letters plus `{End}`, instead of 2^15 label sets. On 2026-09-27 the same policies took
45.8 s (641 states) and 109.4 s (753 states), and `retail_strict.policy` did not compile in
16 minutes.

With explanation tables (`Eventually` and `WithinK` up to 3 for every action, 44 tables),
a full artifact takes about 3.5 minutes for retail and for airline, and 23 s for
`retail_strict.policy`. The runner builds without them, because no decision depends on
them.
