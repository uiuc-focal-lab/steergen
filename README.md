<h1 align="center">Don't Just Flag Errors, Show Models a Way Forward</h1>
<h3 align="center">Steergen: Steering agents with data-temporal policies</h3>

<p align="center"><img src="docs/demo.gif" alt="steergen steering an agent: three refused calls, each answered by one question" width="865"></p>

## Why steering?

**LLM agents are myopic.** They choose each tool call by looking at the step in front of
them. Business policies, however, constrain the *whole* interaction: what must happen later,
in which order, and with which values. So an agent can make a call that looks fine now and
fail three steps later. In the demo, a student orders a $980 laptop, which is within the
$1000 budget. But that laptop requires a $120 warranty, so the task can no longer be finished
within budget.

**Flagging errors is not enough.** Today's guardrails check each call in isolation, or
return only a yes/no verdict. The agent is told *that* it failed, not *how to recover*, so it
retries the same mistake or gives up.

**steergen guides models with actionable feedback.** Policies are written in a declarative language that relates
values across calls, and steergen compiles them into automata. With these it can:

- **anticipate failures.** Before a call runs, it decides exactly whether the task can still
  be completed in a way the policy accepts. A call that leads to a dead end is refused at
  once, not discovered steps later.
- **show a way forward.** Every refusal answers three questions:

  | | Question | The answer helps the agent stop |
  | --- | --- | --- |
  | **Q1** | Can the call succeed with other arguments? *(e.g. `placeOrder(X2, 850)`)* | ignoring future consequences |
  | **Q2** | Can this call ever be accepted? *(e.g. no: the order is finalized)* | repeating a rejected call |
  | **Q3** | What is the shortest way to make it succeed? *(e.g. buy the warranty first)* | skipping a required step |

## How it works

<p align="center"><img src="docs/how_it_works.gif" alt="offline compilation, then a per-call check that allows or refuses with feedback" width="900"></p>

- **Offline, once per policy.** The policy's temporal formula is compiled to an automaton.
  The automaton's extendability and feedback tables are built with quantifier elimination
  and cached. The paper's example takes 37 s.
- **Online, every tool call.** The call is mapped to an event and checked: are its values
  well-formed, and can the task still be completed? The answer comes from evaluating a
  table entry on the stored values, taking about 10 ms. The call is either allowed, or
  refused with feedback the agent uses to revise it.

A policy names write-once **registers** (values fixed once set, like the ordered price), the
**events** (tool calls) that set them (`↓r`) or read them (`↑r`), and an LTLf formula:

```text
policy Shop {
  id : String
  register price : Real
  event order[↓price]()                      well_formed price > 0
  event finalize[↑price](local total : Real) well_formed total == price
  eventLabel Order[↓price]     matches order    when true
  eventLabel Finalize[↑price]  matches finalize when true
  formula G(Order[↓price] implies F Finalize[↑price])   // every order is finalized
}
```

## Quick start

```python
from src import Steer

steer = Steer("policies/paper/equipment_booking.policy", k_max=3, workers=6)
print(steer.report())                    # offline compilation time, per stage

verdict = steer.check("placeOrder", {"id": "u1", "device": "X1", "price": 980,
                                     "kind": "Laptop", "kbd": 0, "mouse": 0})
if not verdict.allowed:
    send_to_agent(verdict.feedback)      # why, and the way forward

steer.done()                             # refused while something is still owed
```

| Start here | |
| --- | --- |
| [QUICKSTART.md](QUICKSTART.md) | Install, mappers (tool calls → events), every option |
| [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) | A walkthrough that runs in seconds |
| [notebooks/paper_overview_example.ipynb](notebooks/paper_overview_example.ipynb) | The paper's example, with its feedback reproduced |
| `examples/quickstart/demo.py` | The demo above (`PYTHONPATH=. python examples/quickstart/demo.py`) |
| [docs/guide.md](docs/guide.md) | The command line, the lower-level API, the policy language |

## Repository layout

| Path | What it holds |
| --- | --- |
| `src/` | The library: parser, automata, offline tables, online monitor, feedback, `Steer` |
| `policies/` | Policies for the paper example, τ²-bench, SOPBench and MANTRA |
| `benchmark/` | Agent benchmarks run with and without steering, and their mappers |
| `examples/`, `notebooks/` | Small policies, the quick-start scripts and notebooks |
| `tests/`, `src/*/tests/` | The test suites: `PYTHONPATH=. pytest` (about 2,200 tests, about 2.5 min) |
| `docs/` | The guide; `make_gifs.py` regenerates the GIFs above |
