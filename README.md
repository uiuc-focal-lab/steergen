# steergen

**Steer LLM agents to follow multi-step policies, and tell them why when they don't.**

![steergen guarding an agent's tool calls](docs/demo.gif)

## Motivation

LLM agents now book orders, move money and change records over many tool calls. The rules
they must follow are rarely about one call. They are about the whole interaction:

- *every order needs a warranty choice and a finalize*;
- *a student's total, including the warranty, must stay within $1000*;
- *the amount you confirm must be the amount you transferred*.

Checking each call on its own misses these rules. In the demo above, ordering the X1 laptop
for $980 is a perfectly valid call. But X1 requires the $120 Gold warranty, so after that call
**no way remains to finish the task within budget**. The agent would only find out later,
when it is too late to back out.

Prompting the agent with the policy does not guarantee compliance, and rejecting a call
without saying why leaves the agent guessing. steergen does three things:

1. **It looks ahead.** Before a call runs, steergen decides whether the conversation can still
   be completed in a way the policy accepts (*prefix extendability*). The X1 order is refused
   the moment it is proposed, not three steps later.
2. **It tracks data, not just event names.** A policy remembers values, such as the price
   ordered or the user's role, in write-once registers, and later conditions refer to them
   (`finalize` must charge exactly the stored price).
3. **It explains.** A refusal tells the agent why the call was refused and what *would* be
   accepted: concrete corrected calls, the shortest way to finish, and what is still owed.

All the hard work happens **offline**: the policy is compiled once into tables (37 s for the
paper's example, then cached). Each check **online** is a table lookup plus a small solver
query, about 10 ms on average.

## How it works

```text
 policy file ──► parse + typecheck ──► automaton (LTLf → DFA) ──► extendability and         ┐
                                                                  explanation tables        │ offline,
                                                                  (quantifier elimination)  │ once, cached
                                                                        │                   ┘
                                                                        ▼
 agent's tool call ──► mapper ──► event ──► monitor: well-formed? still completable? ──► allow
                                                         │                                  ┐ online,
                                                         └──► refuse + explanation ──► agent┘ per call
```

A **policy** declares write-once **registers**, **events** with ports (`↓r` stores a value in
register `r`, `↑r` reads it) and a `well_formed` condition, and **labels** that name events
under conditions. A finite-trace temporal formula (LTLf) over those labels completes the
policy. Each conversation is split into **sequences** by an `id` (e.g. one per customer),
and each sequence is checked separately.

```text
policy Shop {
  id : String
  sort Plan = {Basic, Gold}
  register price : Real
  register plan  : Plan

  event order[↓price]()                     well_formed price > 0
  event warranty[↓plan](local cost : Real)
    well_formed (plan == Basic and cost == 10) or (plan == Gold and cost == 30)
  event finalize[↑price](local total : Real) well_formed total == price

  eventLabel Order[↓price]      matches order    when true
  eventLabel Warranty[↓plan]    matches warranty when true
  eventLabel Finalize[↑price]   matches finalize when true

  formula G(Order[↓price] implies F Warranty[↓plan])
      and G(Order[↓price] implies F Finalize[↑price])
}
```

A **mapper** turns tool calls into policy events. When your tools are named like the
events, you don't need one.

## Quick start

```python
from src import Steer

steer = Steer("policies/paper/equipment_booking.policy", k_max=3, workers=6)
print(steer.report())                    # offline compilation time, per stage

verdict = steer.check("placeOrder", {"id": "u1", "device": "X1", "price": 980,
                                     "kind": "Laptop", "kbd": 0, "mouse": 0})
if not verdict.allowed:
    send_to_agent(verdict.feedback)      # why, and what would be accepted instead

steer.done()                             # refused while something is still owed
```

- **[QUICKSTART.md](QUICKSTART.md)**: install steps, mappers, and every option.
- **[notebooks/quickstart.ipynb](notebooks/quickstart.ipynb)**: a walkthrough that runs in seconds.
- **[notebooks/paper_overview_example.ipynb](notebooks/paper_overview_example.ipynb)**: the paper's example, with its feedback table reproduced.
- **[docs/guide.md](docs/guide.md)**: the command line, the lower-level API, the policy language, and how events are read, checked and explained.

Run the demo above yourself with `PYTHONPATH=. python examples/quickstart/demo.py`.

## Repository layout

| Path | What it holds |
| --- | --- |
| `src/` | The library: parser, automata, offline tables, online monitor, explanations, `Steer` |
| `policies/` | Policies for the paper example, τ²-bench, SOPBench and MANTRA |
| `benchmark/` | Agent benchmarks run with and without steering, and their mappers |
| `examples/` | Small policies and the quick-start scripts |
| `notebooks/` | The quick start and the paper example |
| `tests/`, `src/*/tests/` | The test suites (`pytest`) |
| `bench/` | Performance measurements |

## Tests

```bash
PYTHONPATH=. pytest            # about 2,200 tests, about 2.5 minutes
```
