# MANTRA operations: the SOP as three policies

The operations SOP (`data/MANTRA/environments/operations/instructions.md`) as three steergen
policies, one per part of the SOP. Each rule quotes the SOP line it encodes
(`instructions.md:<line>`); rules with no SOP line are tagged `[derived]` or `[protocol]`.

| File | SOP | Sequence (slice) | Rules |
|---|---|---|---|
| `operations_hardware.policy` | 4, Hardware Procurement & Logistics | `hw:<item_id>` | U1, H1–H9 |
| `operations_software.policy` | 2, Digital Asset Acquisition | `sw:<software>` | S1–S4 |
| `operations_travel.policy` | 3 and 5, Travel & Expense, Compliance | `trip:<origin>-><destination>` | U1, T1–T15 (with T5b) |

The user's request is an event, `user_request(text)`, the first of every hardware and travel
sequence. The policies' labels read it: a residential address, an urgent business need, a
stated priority, a waiver id the user gives.

The mapper is `benchmark/mantra/operation.py`. The notes on these policies are kept with
the cross-check in `examples/mantra/sop`:
- `SOP_MAP.md`: every SOP line, and the rule that encodes it;
- `NOT_ENCODED.md`: every SOP line no rule encodes, and why; the cases where the policies
  and MANTRA's checks disagree; the rules decided by the user (marked "the user's
  decision").

The policy files there are the same text (`examples/mantra/sop/operations_*.policy`); these
are the ones the benchmark runs.
