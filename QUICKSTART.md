# Quick start

steergen checks an agent's tool calls against a **policy** before they run. A call is refused
if it breaks a rule now, *or* if after it there is no way left to finish the task in a way
the policy accepts. A refused call comes with feedback for the agent: why it was refused,
and what would be accepted instead.

## 1. Install (once)

```bash
conda create -n steergen -c conda-forge python=3.11 spot graphviz
conda activate steergen
pip install lark z3-solver networkx ltlf2dfa pytest hypothesis jupyterlab

# MONA (needed to compile policies; not to run compiled ones)
git clone --depth 1 https://github.com/cs-au-dk/MONA.git
cd MONA && ./configure --prefix="$CONDA_PREFIX" && make && make install && cd ..
```

Nothing is pip-installed from this repository. Run everything from the repository root, with
`PYTHONPATH=.`.

## 2. Run the examples

```bash
PYTHONPATH=. python examples/quickstart/quickstart.py      # the paper's booking policy
PYTHONPATH=. python examples/quickstart/custom_mapper.py   # tools named unlike the events
jupyter lab notebooks/quickstart.ipynb                     # the walkthrough
```

The first run of `quickstart.py` compiles the paper policy, which takes about 40 s with 6
workers. Later runs load the cached result from `out/steer/` almost instantly.

## 3. Use it in your code

```python
from src import Steer, Map

steer = Steer("my.policy", k_max=3)    # compiles once, cached; edits recompile
print(steer.report())                   # offline compile time, per stage

verdict = steer.check("placeOrder", {"id": "u1", "device": "X2", "price": 850,
                                     "kind": "Laptop", "kbd": 0, "mouse": 0})
if not verdict.allowed:
    reply_to_agent(verdict.feedback)

steer.done()       # the agent says it is finished: refused if something is still owed
```

| You have | Pass |
| --- | --- |
| one policy | `Steer("a.policy")` |
| several | `Steer(["a.policy", "b.policy"])` or `Steer({"part": "a.policy", ...})` |
| tools named like the events, sequence in `id` | no mapper |
| other tool names or arguments | `mapper={"tool": Map("event", slice="arg", fields={"field": "arg"}), "other_tool": None}` |
| events read from a tool's output | `results={"tool": Map("event", ...)}`, then `steer.observe(tool, args, output)` |
| anything more involved | an object with `src.guard.Mapper`'s methods (see `benchmark/*/`) |

Other helpers:

| Helper | What it does |
| --- | --- |
| `steer.would_allow(tool, args)` | checks a call without recording it |
| `@steer.tool` | wraps a function as a guarded tool; it raises `Refused` with `.feedback` |
| `steer.tool_schemas()` | JSON-schema tool definitions read from the policy |
| `steer.reset()` | starts a new episode |
| `steer.log` | every check, with its events and feedback |
| `steer.timings()` | the compile report as data |

`Steer` options:

| Option | Default | What it controls |
| --- | --- | --- |
| `k_max` | 3 | how far ahead explanations look |
| `workers` | 1 | parallel compilation of the explanation tables |
| `cache_dir` | `"out/steer"` | where compiled policies are cached; `None` turns caching off |
| `rebuild` | `False` | `True` forces a recompile |
| `semantics` | `"coop"` | `"game"` treats tool results as adversarial |
| `enforce` | `True` | `False` records refusals but allows every call |

## 4. Writing a policy

Start from `examples/quickstart/shop.policy` (small, with comments) or
`policies/paper/equipment_booking.policy` (the paper's example). `docs/guide.md` explains the
language and the lower-level API (`src/api.py`).
