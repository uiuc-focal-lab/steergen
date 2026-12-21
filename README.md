# steergen

Guiding multi-turn LLM generation with write-once data-temporal policies, and explaining to
the model *why* a proposed action was flagged.

The monitor decides, before an action is committed, whether any compliant finite completion
still exists — the **prefix-extendability** problem — and when none does, names the
obligation that blocks it.

**New here? Start with [`QUICKSTART.md`](QUICKSTART.md)** and `notebooks/quickstart.ipynb`.

## Setup

Spot ships only through conda-forge, and MONA is packaged for neither Homebrew nor
conda-forge, so it is built from source:

```bash
conda create -n steergen -c conda-forge python=3.11 spot graphviz
conda activate steergen
pip install lark z3-solver networkx pytest hypothesis ruff mypy coverage ltlf2dfa graphviz

git clone --depth 1 https://github.com/cs-au-dk/MONA.git
cd MONA && ./configure --prefix="$CONDA_PREFIX" && make && make install
```

Nothing is installed into site-packages: the repository root is the import root, so modules
are imported as `src.parser`, `src.core` and so on, and `pytest` is run from the root.

MONA and `ltlf2dfa` are needed to *compile* a policy, not to *run* a compiled artifact:
every formula is translated by `ltlf2dfa` and turned into a minimal automaton by MONA. Spot
is used by the tests, as an independent translation of future-only formulas, and by the
legacy route kept as a test oracle.

```bash
pytest                          # every suite
pytest src/parser/tests         # one package's unit tests
pytest tests                    # the high-level suites only
pytest --require-backends       # fail, rather than skip, if Spot or MONA is missing
ruff check src tests conftest.py
```

There are 1374 tests. The default run skips 52 slow differentials, and `pytest --slow` runs
them too.

A missing Spot or MONA fails nothing — it silently removes whole suites, and the past
fragment is covered only by the tests MONA gates. The session therefore ends with a warning
naming what went untested. **In CI, run with `--require-backends`** (or
`STEERGEN_REQUIRE_BACKENDS=1`): a green run that quietly skipped the past fragment is worse
than a red one.

## Repository structure

The repository root is the import root: modules are imported as `src.parser`, `src.core`
and so on, and nothing is installed into site-packages. Unit tests sit in a `tests/`
directory beside the package they test. The top-level `tests/` holds only the suites that
cross package boundaries.

The packages form a pipeline. A policy is **parsed and type-checked** (`parser`), its
formula is **compiled to an automaton** (`automata`), and the **extendability tables** are
precomputed (`offlineProcessor`). All of it is saved as an **artifact** (`artifact`). At
run time a model's reply is **decoded** (`ingest`) and **checked** (`onlineProcessor`), and
a rejection is **explained** (`explain`). `core` holds what both the offline and the online
halves read, so a loaded artifact never imports the compiler.

```text
steergen/
├── README.md
├── pyproject.toml        project metadata, dependencies, pytest markers, ruff settings
├── conftest.py           shared fixtures, --slow / --require-backends, missing-backend warning
├── examples/             example policies used by the docs, CLI and end-to-end tests
├── bench/                performance checkpoints
├── benchmark/            running MANTRA, SOPBench, tau², TempSpecGen with Claude, guarded or not
├── notebooks/            an executable tour of the library, for experimenting
├── src/
│   ├── __init__.py       package marker
│   ├── __main__.py       `python -m src ...` entry point; hands off to cli.py
│   ├── api.py            the library interface: compile, open, check, explain, guidance
│   ├── cli.py            the command line over api.py
│   ├── core/             shared runtime data types: sorts, theory AST, regex, events, DFA
│   ├── parser/           policy source -> AST -> type-checked CheckedPolicy
│   ├── automata/         temporal formula -> validated deterministic symbolic automaton
│   ├── ingest/           untrusted model output -> typed RawEvent; the wire contract
│   ├── offlineProcessor/ Z3 lowering, step relations, CoReach tables, objectives, QE
│   ├── onlineProcessor/  slice state, the concrete step, the staged S1–S5 monitor
│   ├── explain/          feedback for a rejection: alternatives, paths, obligations, cores
│   └── artifact/         the compiled bundle: build (offline), codecs, save/load (runtime)
└── tests/                cross-package suites: differentials, conformance, end to end
```

### `examples/`

| File | Policy |
| --- | --- |
| `confirm_high_transfer.policy` | Every high-value transfer must later be confirmed for the same amount. This is the running example below. |
| `approve_before_pay.policy` | Past fragment: a payment is legal only after an approval of the same account (`O`). |
| `audited_approval.policy` | Mixed past/future: every payment follows an approval that is audited at some point (`O(... and F ...)`). |
| `countdown.policy` | `Fire` needs three `Step`s immediately before it (`Y Y Y`), and a start colour other than `R`. |
| `open_close.policy` | Every opened file must be closed, and a file under `usr/` may never be closed (data rules out a completion). |
| `file_access.policy` | Files are read or written only while open, every open is closed, and nothing under `usr/bin` or `usr/lib` is written. One sequence per (user, file). |
| `owner_release.policy` | A claimed resource must be released before the sequence ends, and only by its owner (`id` in conditions). |
| `agentC/` | The tau-bench retail and airline policies that Agent-C (arXiv 2512.23738) enforces, restated rule by rule next to Agent-C's own specs and state checks, with a scenario runner. See its README. |
| `mantra/` | All 285 MANTRA cases (arXiv 2605.06334) translated to policies, checked against MANTRA's own evaluator on generated traces and through the monitor. Needs a MANTRA checkout in `data/`. See its README. |

### `notebooks/`

| File | Purpose |
| --- | --- |
| `quickstart.ipynb` | Start here: a policy, compiling it (with timings), checking tool calls, reading the feedback, ending a task, mappers, guarded tools. |
| `paper_overview_example.ipynb` | The paper's equipment-booking example: compiled with its timings, and the paper's feedback table reproduced trace by trace. |
| `steergen_playground.ipynb` | Compiling (feasible letters, ltlf2dfa and MONA, the legacy route as a cross-check), printing automata, mock LLM replies, extendability checks, explanations and objectives, on `file_access.policy` and an inline transfer policy, plus a stored Agent-C artifact. Run it with the `steergen` kernel: `conda install -c conda-forge jupyterlab`, then `jupyter lab notebooks/steergen_playground.ipynb`. |

### `benchmark/`

Runs four agent benchmarks with Claude on Bedrock in one shared agent loop, with an optional
guard in front of every tool call: none, a steergen policy, or Agent-C's checker. Each
benchmark keeps its own environment, users and scorer. The key goes in the gitignored
`secrets/api_keys.env`; the checkouts go under `data/`. See `benchmark/README.md` for setup,
the commands and what differs from each benchmark's own runner.

| Directory | Contents |
| --- | --- |
| `common/` | The Bedrock model and a scripted stand-in, the agent loop and simulated users, the guard interface and the steergen guard, the CLI helpers, the key loader. |
| `mantra/`, `sopbench/`, `tau2/`, `tempspecgen/` | Per benchmark: `env.py` (the adapter), `run.py` (`python -m benchmark.<name>.run`) and a notebook for trying a few examples. |
| `agentc/` | Agent-C's own checker and state oracles as a guard, and the tau² retail and airline specs. |

### `bench/`

| File | Purpose |
| --- | --- |
| `profile.py` | `python -m bench.profile` measures compile time, artifact size and per-query cost. |
| `compile_stages.py` | `python -m bench.compile_stages` times each stage of the legacy compilation route (Spot, MONA monitors, product, CoReach, explanation tables) per policy, under a cap. |
| `budget.policy` | A stress policy with integer locals on every edge, so every table entry carries existential locals. |

### `src/core/`: shared runtime types

Everything here is read by both the compiler and the monitor, so none of it imports the
parser, the automaton compiler or Spot.

| File | Purpose |
| --- | --- |
| `sorts.py` | The sorts: `Bool`, `Int`, `Real`, `String`, and nominal enums. Aliases such as `sort Money = Real` are transparent. |
| `diagnostics.py` | Source-located `Diagnostic`s with stable error codes, the only way the compiler reports a failure. |
| `theory_ast.py` | The typed, backend-neutral AST for guards and well-formedness conditions, with substitution and freshening. |
| `theory_pretty.py` | Prints typed theory formulas back as policy-language source, for messages and task blocks. |
| `evaluate.py` | Evaluates the typed theory AST on concrete values. The monitor uses it at S3 and S4. |
| `regex.py` | The regular-expression sublanguage used in `in re"..."` guards, which is regular by design. |
| `regex_dfa.py` | Regex membership by a DFA built from our own regex AST: linear time, and stored in the artifact. |
| `ports.py` | Ports `↓r` (bind a register) and `↑r` (read one). |
| `events.py` | `RawEvent`, the concrete typed input to the monitor. |
| `policy.py` | `PolicyView`: the schemas, labels and registers the runtime reads, without the parser. |
| `dfa.py` | `SymbolicDFA`, the project's own deterministic automaton with symbolic guards over 2^AP. `End` is an ordinary proposition. |
| `tests/` | Unit tests: evaluator, regex parser, regex DFA (against Python `re` and Z3), theory AST. |

### `src/parser/`: policy source to checked policy

| File | Purpose |
| --- | --- |
| `grammar.lark` | The policy grammar (LALR): sorts, registers, events, event labels, goals, the temporal formula. |
| `ast.py` | The source AST, with spans on every node, including the temporal formula nodes. |
| `parse.py` | Policy source to AST. Lark errors become diagnostics. Also `parse_formula` for a bare formula. |
| `pretty.py` | Canonical, fully parenthesised printing. Parsing it again gives the same AST. |
| `typecheck.py` | Name resolution and static semantics. It checks sorts, port signatures, and that every event has a label, and produces a `CheckedPolicy`. |
| `fragment.py` | Classifies the formula as `FUTURE_ONLY`, `PAST_IN_FUTURE` or `MIXED_NESTED`, which picks the compilation route. |
| `tests/` | Grammar cross-checks (LALR vs Earley, precedence), parsing and round trips, type checking. |

### `src/automata/`: temporal formula to automaton

`compile.py` sends every formula — future, past and mixed alike — through `ltlf2dfa`'s own
translation to MONA, which does every product and every minimization. The formula is
conjoined with a constraint that only *feasible letters* occur: an event carries the labels
of one action, so of 2^|labels| label sets only a handful can appear (`offlineProcessor/
letters.py` computes them exactly). The automaton is then restricted to those letters, where
it is minimal, and validated on them. The pre-M13 routes — Spot for future-only formulas, an
abstraction and product for past subformulas, a first-order translation for mixed nesting —
stay runnable (`route="legacy"`) as test oracles.

| File | Purpose |
| --- | --- |
| `compile.py` | Entry point: a checked policy to a validated deterministic symbolic automaton over its feasible letters; `route="legacy"` selects the oracle routes. |
| `mona_backend.py` | The default route: our AST to `ltlf2dfa` formula objects, the feasible-letter constraint, MONA, and a direct reader of MONA's automaton listing. |
| `backend.py` | The backend protocol, the alphabet coding the backends share, and `TranslationError` / `BackendUnavailable`. |
| `spot_backend.py` | Adapter for Spot (LTLf to DFA): the legacy route and a test oracle for future-only formulas. |
| `ltlf2dfa_backend.py` | Adapter for MONA through `ltlf2dfa`. It compiles pure-past monitors and parses MONA's output. |
| `fol_backend.py` | Legacy route for mixed past/future formulas: our own first-order translation for MONA. Also runs MONA for the other backends. |
| `past_abstraction.py` | Replaces maximal pure-past subformulas with fresh atoms. |
| `product.py` | Products: the legacy past-monitor product, and the objective product over feasible letters (by lookup) that objective tables use. |
| `semantics.py` | A direct finite-trace evaluator for the temporal AST. Every backend is checked against it. |
| `validate.py` | Checks that every imported or composed automaton is deterministic and complete, and conforms to `semantics.py` — over its feasible letters when it has them. |
| `analysis.py` | Structural facts computed at compile time and cached in the artifact: predecessors, which states can still reach a terminal state, and dead states. |
| `render.py` | Prints an automaton as text or DOT (`python -m src.automata.render`). A debugging aid only. |
| `symbolic_dfa.py` | Re-exports `core.dfa`. |
| `tests/` | Backends, past abstraction and product, the evaluator, the guard algebra, rendering, validation (on malformed automata). |

### `src/ingest/`: model output to typed event

| File | Purpose |
| --- | --- |
| `event_json.lark` | The wire grammar: strict RFC 8259 JSON with no extensions. |
| `json_parse.py` | LLM text to a span-carrying JSON tree. A recorded, offset-preserving repair pass handles fences, comments, trailing commas and Python literals. |
| `decode.py` | JSON tree to a typed `RawEvent`, directed by the policy's sorts. It reports every problem in one pass. |
| `schema.py` | The wire contract given to the generator: a JSON Schema per event and the prose `task_block`. |
| `tests/` | JSON parsing and repairs, decoding, and a differential showing schema and decoder accept the same objects. |

### `src/offlineProcessor/`: extendability, precomputed

| File | Purpose |
| --- | --- |
| `theory_z3.py` | Lowers the typed theory AST to Z3. |
| `naming.py` | Variable names shared by the step relation, the tables and the artifact (for example `x@r`, `y@r`). |
| `symbolic.py` | Step relations in Z3, freshened per use. Shared by the oracles and the construction. |
| `step_relation.py` | The symbolic step relation, split into `H_B` (stay in mask `B`) and `U_{B,B'}` (bind new registers). |
| `coreach.py` | The layered `CoReach` construction: one formula per state and register mask, meaning "a compliant completion exists". |
| `table.py` | The table as the monitor sees it: entries, register sorts, the S5 query, and the `QueryMemo` answer cache. |
| `cache.py` | Saving and loading a single table as JSON with SMT-LIB2 formulas, keyed by policy, format, compiler version and objective. |
| `reduce.py` | Offline quantifier elimination, so every table entry is quantifier-free and S5 is only evaluation. |
| `string_qe.py` | Exact elimination of string existentials using automata (emptiness, counting, witnesses) instead of Z3's string solver. |
| `objective.py` | Objectives `Eventually(A)` and `WithinK(A, k)`: extendability with a goal, over a product automaton. |
| `letters.py` | Which letters each action can produce (all-solutions enumeration, one solver check per letter), the feasible alphabet, objectives about actions, and the hidden `@A` labels. |
| `baseline.py` | Two bounded oracles for extendability. These are test instruments and are never used by the monitor. |
| `tests/` | Z3 lowering, step relations, `CoReach` and its artifact, the oracles, objectives, letters, quantifier elimination. |

### `src/onlineProcessor/`: the monitor

| File | Purpose |
| --- | --- |
| `slice_state.py` | Each sequence's configuration `(q, B, nu)`: automaton state, bound-register mask, and write-once values. |
| `concrete_step.py` | Stages S3 and S4: register binding, well-formedness, exact labels, and the automaton step. |
| `monitor.py` | The staged monitor: string → JSON → `RawEvent` → binding → labels → extendability. Commits only after S5 passes. It also handles local and global `End`. |
| `result.py` | The decision types: accept, the rejection kinds (`REJECT_SHAPE`, `REJECT_TEMPORAL`, …), and the stage each rejection comes from. |
| `tests/` | Slice state, the concrete step, the pipeline stage by stage, the query memo, objectives in the monitor. |

### `src/explain/`: why an action was rejected

| File | Purpose |
| --- | --- |
| `search.py` | The symbolic search the other modules build on: moves, symbolic prefixes, and decoding a model back to events. |
| `counterfactual.py` | Alternatives: one accepted event per `(action, letter)` from the current configuration, ranked. |
| `cascade.py` | Where the rejected action can still go: `NOW`, `WITHIN d`, `LATER_THAN k_max`, or `IMPOSSIBLE`. |
| `paths.py` | Up to N concrete paths that reach the action within `d` events. Each is replayed before it is shown. |
| `obligations.py` | What a state still owes, ignoring data: must-have and can-never actions and labels, and the fewest events to a legal end. |
| `core_extract.py` | Which stored values rule out every completion, as an UNSAT core. |
| `feedback.py` | `Feedback`, the one value a temporal rejection carries, assembled within a time budget. |
| `render_llm.py` | Renders `Feedback` as JSON (a tool result) and as prose for the generator. |
| `tests/` | Alternatives, cascade and paths, obligations and cores, and assembled feedback. `support.py` holds shared setup. |

### `src/artifact/`: compile once, run anywhere

| File | Purpose |
| --- | --- |
| `bundle.py` | The `Artifact`: policy view, automaton, tables, letters map and obligations, plus `save`/`load`. Loading imports no compiler. |
| `build.py` | Builds an artifact from a checked policy. This is the offline half, and it imports the whole compiler. |
| `codec.py` | JSON encodings, each with an exact inverse, for everything the artifact stores except the tables. |

### `tests/`: cross-package suites

| File | What it checks |
| --- | --- |
| `test_automata_conformance.py` | Compiled automata agree with the direct semantics. Spot and MONA agree on the future fragment. |
| `test_mixed_temporal.py` | Mixed past/future compilation: exact on arbitrary nesting, the same language as the other routes, and end to end. |
| `test_mona_route.py` | The default route: the same language as every legacy route and Spot, conformance on generated formulas, and — over feasible letters — agreement with the legacy automaton, minimality, and the artifact round trip. |
| `test_theory_differential.py` | The Python evaluator and Z3 agree on the same checked AST. |
| `test_extendability_differential.py` | `CoReach` against both bounded oracles, at every configuration of generated policies. |
| `test_extendability_regressions.py` | Extendability cases that depend on data, not only on the automaton graph. |
| `test_objective_differential.py` | Every objective table against the oracles. |
| `test_action_objectives.py` | Objectives about an action, against an oracle that reads the action name. |
| `test_label_hygiene.py` | A label left out of a letter means false, never "not computed". |
| `test_ingest_end_to_end.py` | Policy source → model output → typed `RawEvent` on the shipped examples. |
| `test_policy_end_to_end.py` | Policy source through to a satisfiable guard and a checked witness. |
| `test_slice_id_and_local_end.py` | `id` in conditions, and a per-sequence `End`. |
| `test_tuple_slice_id.py` | The `id` declaration: tuple ids read as `id[i]`, checked online, fixed in explanations, round-tripped through artifacts and JSON traces. |
| `test_artifact.py` | The artifact carries everything the online phase reads, and nothing is recomputed after loading. |
| `test_cli.py` | Each CLI command's output and exit status. |
| `test_render_examples.py` | The shipped example policies compile and print. |
| `policy_generator.py` | Helper: small random policies over finite sorts, for exhaustive differentials. |
| `explain_policies.py` | Helper: named policies shared by the explanation tests. |

## Quick start: guard an agent's tool calls

`Steer` takes policy files (and, if the tools are not the policy's events, a mapper) and
gives back a guard for tool calls. It compiles each policy once, caches the artifact, and
reports how long the offline compilation took.

```python
from src import Steer, Map

steer = Steer("policies/paper/equipment_booking.policy", k_max=3, workers=6)
print(steer.report())
# steergen — offline compilation
#   equipment_booking  [EquipmentBooking]  compiled in 37.3 s
#       9 automaton states · 6 events · 5 registers · 24 explanation tables (k_max=3)
#       parse and typecheck 0.03 s · automaton 0.32 s · extendability table 1.26 s · explanation tables 35.73 s
#       artifact: out/steer/equipment_booking-07902e7dbebb-k3-coop.artifact.json

verdict = steer.check("placeOrder", {"id": "u1", "device": "X2", "price": 850,
                                     "kind": "Laptop", "kbd": 0, "mouse": 0})
if not verdict.allowed:
    tell_the_agent(verdict.feedback)   # why, and what would be accepted instead
steer.done()                           # refused, with the shortest way to finish, if owed
```

- **Policies**: a path, a list of paths (each part named by its file stem), or `{part: path}`.
- **Cache**: `out/steer/`, keyed by the policy text, `k_max`, `semantics` and `explain`.
  Editing a policy recompiles it. A cached load takes milliseconds, and `report()` still shows
  the timings of the run that compiled it (`steer.timings()` gives them as data).
- **Mapper**: leave it out when each tool *is* an event. The tool name is then the event, its
  arguments are the fields, and `id` names the sequence. Otherwise pass a dict:
  `{"buy": Map("placeOrder", slice="user", fields={"price": "total"}), "search": None}`,
  plus `results={"get_user": Map("userDetails", slice="user")}` for events read from a
  tool's output (`steer.observe(tool, args, output)`). For anything a table cannot express,
  pass an object with the `src.guard.Mapper` methods.
- **Helpers**:
  - `steer.would_allow(tool, args)` checks a call without committing it.
  - `@steer.tool` wraps a function so the call is checked before it runs (raising
    `Refused`) and observed after.
  - `steer.tool_schemas()` gives JSON-schema tool definitions read from the policy.
  - `steer.reset()` starts a new episode.

A runnable version is `examples/quickstart/quickstart.py`.

## Compile once, check and explain anywhere

A policy is compiled **once**, offline, into an artifact; every process that monitors or
explains loads it and derives nothing. The artifact is one JSON document (formulas as
SMT-LIB2, never pickled) holding:

- the **policy view** — sorts, registers, event schemas, labels (hidden `@A` ones included),
  the labels the formula reads;
- the **automaton** — states, guards, accepting and terminal states, and the structural set
  S4 reads;
- the **tables** — plain `CoReach`, each registered objective's, and for every action
  `Eventually(@A)` and `WithinK(@A, k)` for `k = 1..k_max` (what explanations read);
- the **letters map** (action -> the label sets it can produce) and each state's
  structural **obligations**.

Loading parses; it does not compute. The explanation tables are parsed the first time an
explanation reads them. A loaded artifact imports no parser, no automaton compiler and no
Spot, and refuses to serve a different policy, format or compiler version. A test runs check,
explain, guidance and outlook in a fresh process with every derivation function replaced by
one that raises.

### From the command line

```bash
python -m src compile examples/countdown.policy -o countdown.json   # the only step needing Spot
python -m src check countdown.json reply.json --history trace.jsonl # exit 0 accept, 1 reject
python -m src explain countdown.json reply.json                     # decide without committing
python -m src guide countdown.json --slice s                        # valid next actions, owed
python -m src guide countdown.json --slice s --action Fire          # how soon can Fire happen
python -m src replay countdown.json trace.jsonl --end               # a whole trace, then End
python -m src task countdown.json                                   # the prompt's contract
python -m src info countdown.json                                   # what the artifact holds
python -m src graph countdown.json --dot                            # the automaton
```

A reply is a file, `-` for standard input, or the JSON itself; a trace is one event, a JSON
array, or JSON Lines. `--json` prints the same facts as data. `compile --objective
'WithinK(Confirmed, 3)'` registers an objective that `check --require` can then insist on.

```text
$ python -m src check countdown.json '{"id": "s", "action": "Fire", "payload": {"c": "G"}}' \
      --history start.jsonl
REJECT_TEMPORAL at S4

## Problem
<llm>:1:1: E_NO_COMPLETION: after Fire, no sequence of actions can reach a legal ending from
here (stored values: c='G')

## Rejected event
Fire(c='G') [labels: Fire]

## Why
After this event no sequence of actions can reach a legal ending, whatever the values.

## Valid next actions now
- Start(c='G') [labels: Start]
- Step() [labels: Step]
- End

## When Fire can still happen (example sequences that would be accepted)
Fire becomes possible after 3 other event(s) at the earliest (4 including it). For example:
1. Step() [labels: Step] -> Step() [labels: Step] -> Step() [labels: Step] -> Fire(c='G') [labels: Fire]

## How to fix
- Choose a different action, or different values for the registers this action would bind:
  registers are write-once and cannot be changed later
```

The text is sectioned under `## ` headings so a model can find the part it needs. It never
names automaton states or edges: those are the monitor's implementation, and a path of events
says the same thing in terms the model can act on. The `Feedback` value keeps them for
inspection; the prose and the JSON (`--json`, `api.result_to_dict`) leave them out.

### From Python

```python
from src import api

api.save_artifact(api.compile_file("examples/countdown.policy"), "countdown.json")  # offline

session = api.Session.open("countdown.json")     # online: Z3 only
prompt = session.task_block()                    # policy + event contract for the task
result = session.check(reply)                    # S1-S5; commits on ACCEPT only
if not result.accepted:
    feedback_text = api.render(result)           # diagnostics, repairs, feedback
    feedback_data = api.result_to_dict(result)   # the same, as a tool result
session.explain(reply)                           # decide + explain, commits nothing
session.guidance("s")                            # valid next actions and what is owed
session.outlook("s", "Fire")                     # NOW / WITHIN d (+ paths) / LATER / IMPOSSIBLE
session.end("s"); session.end()                  # local End, global End
```

`Session` is a convenience over functions that take a `Monitor`, for code that holds its own:
`api.open_monitor(artifact)`, `api.check`, `api.would_accept`, `api.explain`,
`api.guidance`, `api.outlook`, `api.end`, `api.replay`, `api.read_events`, and the renderers
`api.render`, `api.result_to_dict`, `api.to_text`, `api.to_data`. Only `compile_policy` and
`compile_file` import the compiler, and only when called.

The sections below use the in-process path (`build(policy, compiled)`), which computes the
same things on demand; it is what the tests compare the artifact path against.

## Printing an automaton

```bash
python -m src.automata.render examples/confirm_high_transfer.policy
python -m src.automata.render examples/approve_before_pay.policy --dot | dot -Tsvg -o a.svg
```

On the example policy below:

```text
automaton for ConfirmHighTransfer
  fragment    FUTURE_ONLY
  alphabet    Confirmed, End, HighValueTransfer, Transfer
  states      3   initial 0   accepting {1}   terminal {0, 1}
  transitions 6

  state 0  [initial, terminal]
      !Confirmed & HighValueTransfer  ->  2
      !HighValueTransfer | Confirmed  ->  1

  state 1  [accepting, terminal]
      !Confirmed & HighValueTransfer  ->  2
      !HighValueTransfer | Confirmed  ->  1

  state 2
      !Confirmed  ->  2
      Confirmed   ->  1
```

State 2 is the only non-terminal state: a high-value transfer is awaiting its confirmation,
so the run cannot end there. `terminal` marks the states from which `{End}` is accepted,
which is the specification's `Terminal(q)` and what the global-`End` check will use.

For a past-fragment policy the state labels show the product's components — `(1x2)` is
future state 1 paired with past-monitor state 2:

```bash
$ python -m src.automata.render examples/approve_before_pay.policy
automaton for ApproveBeforePay
  fragment    PAST_IN_FUTURE
  alphabet    Approve, End, Pay
  states      5   initial 0   accepting {1, 3}   terminal {0, 1, 3}
  ...
  state 3  [accepting, terminal, sink]  (1x2)
      true  ->  3
```

Rendering is a debugging and explanation aid; the monitor reads the automaton, never this
text.

## Reading an event from a model

The monitor's semantics start at a typed event; a model emits a string. `ingest` is the
stage between, and it reports what it had to fix rather than quietly tolerating it.

A realistic reply, fence and all:

~~~text
Sure:
```json
{
  "id": "txn-42",
  "action": "Transfer",
  // over the threshold
  "payload": {"amount": 5000.25, "path": "/accounts/17/transfers"},
  "locals": {"limit": 1000, "ch": "Wire"},
}
```
~~~

```python
from src.ingest import decode_events
from src.parser.parse import parse
from src.parser.typecheck import check

policy = check(parse(open("examples/confirm_high_transfer.policy").read()))
decoded = decode_events(reply, policy)

decoded.events[0]
# txn-42: Transfer[amount=Decimal('5000.25'), path='/accounts/17/transfers']
#         (ch='Wire', limit=Decimal('1000'))

[d.code for d in decoded.repairs]
# ['W_JSON_FENCE', 'W_JSON_COMMENT', 'W_JSON_TRAILING_COMMA']
```

The grammar in `src/ingest/event_json.lark` is strict RFC 8259. Code fences, comments,
trailing commas and `True`/`False`/`None` are handled by a repair pass that runs before the
lexer, preserves every character offset, and reports each rewrite — so a diagnostic still
points at the model's own text, and the generator can be told to stop needing the repair.

Decoding is directed by the policy's sorts, not by JSON shape: `5000` becomes a `Decimal` for
a `Real` register, `"Wire"` is checked against its enum's members, an unknown field is an
error rather than ignored, and every problem in an event is reported in one pass:

```text
<llm>:2:41: E_UNKNOWN_FIELD: payload has no field 'pathh'
  note: did you mean 'path'?
<llm>:2:24: E_SORT_MISMATCH: payload.amount must be a Real, found a string
<llm>:2:13: E_MISSING_FIELD: payload.path is required and was not given
  note: it is declared as path : String
<llm>:3:34: E_UNKNOWN_ENUM_MEMBER: locals.ch is not a member of Channel: 'SWIFT'
  note: declared members: Wire, ACH, Internal
```

## Telling the generator what to emit

A task carries the policy definition together with the schema of every event it may emit, so
the monitor can expect a parsable object rather than hope for one. Both come from the policy:

```python
from src.ingest import json_schema, task_block

json_schema(policy, "Transfer")   # JSON Schema 2020-12, for constrained decoding or a tool
task_block(policy, ("Transfer",), source=policy_source)   # the prose block for a prompt
```

`task_block` states what a schema cannot — well-formedness is arithmetic over several fields,
so it is written out in policy syntax instead:

```text
### Transfer

- `payload`: `amount` : Real, `path` : String
- `locals`: `limit` : Real, `ch` : Channel (one of Wire, ACH, Internal)
- allowed only when: `amount > 0 and limit >= 0 and ch in [Wire, ACH] and path in re"/accounts/[0-9]+/transfers"`
- counts as `Transfer`
- counts as `HighValueTransfer` when `amount > limit`
```

The property that makes this worth emitting is that the schema and the decoder accept exactly
the same objects — a contract the checker disagrees with would reject the generator for
following instructions. A Hypothesis differential builds valid events, mutates them, and
asserts the two agree.

## Checking a candidate action

The monitor is a staged pipeline over one model reply. Each stage either hands the next one
its input or stops with a rejection localized *where that stage can still explain it* —
and nothing commits until the last stage passes.

```text
  string ─S1─> JSON ─S2─> RawEvent ─S3─> (B', nu') ─S4─> q' ─S5─> commit
         syntax     shape        binding,        labels,     extendability
                                 well-formed     delta,
                                                 structural
```

```python
from src.onlineProcessor.monitor import build

monitor = build(policy, compile_policy(policy))
monitor.check_candidate(reply)   # ACCEPT, or a localized rejection
monitor.check_end()              # Terminal(q) per slice, never CoReach
```

A rejection names the stage, points into the model's own text, and says what would have been
right:

```text
REJECT_LOCAL at S3b

## Problem
<llm>:1:61: E_NOT_WELL_FORMED: Transfer requires `amount > 0`, which is false here
  note: with amount=0

## How to fix
- Make `amount > 0` true

REJECT_BINDING at S3a

## Problem
<llm>:1:61: E_REBIND_CONFLICT: amount is already bound to 5000 in this slice, and this event
offers 77

## How to fix
- Registers are write-once: use 5000 for amount, or start a new slice id
```

S5 asks whether any compliant completion still exists, and it is exact: the monitor
substitutes the stored values into a formula precomputed offline for its `(q, B)` and asks
Z3. That is what catches the case a graph cannot see:

```text
REJECT_TEMPORAL at S5

## Problem
<llm>:1:1: E_NO_COMPLETION: after Transfer, the values already stored rule out every
completion (stored values: amount=5000)
```

Here a large transfer obliges a `Confirm` of the same amount, but `Confirm` is only
well-formed below 1000 and `amount` is write-once. The automaton still has the path; the data
rules out every way of taking it. A solver timeout is `UNKNOWN_SOLVER` and never commits.

## Extendability, offline

`CoReach[q,B](x_B)` — one formula per automaton state and register mask, parameterised by
the stored values — is built by the layered construction of spec §6.3. The full artifact
(above) stores it with everything else; a single table can also be saved and loaded on its
own (JSON with SMT-LIB2 formulas):

```python
from src.offlineProcessor.coreach import compute_coreach
from src.offlineProcessor.step_relation import StepRelation
from src.offlineProcessor.cache import ArtifactKey, save, load

table = compute_coreach(StepRelation(policy, compiled.dfa))
table.template(2, {"amount"})      # Or(Not(1000 <= x@amount), ...)  — a formula, not a bool
save(table, ArtifactKey.of(policy_source), "policy.coreach.json")
```

A loaded table imports no parser, no automaton compiler and no Spot, and refuses to load
against a different policy source. `src/offlineProcessor/baseline.py` holds the two bounded
oracles that the construction is tested against; they are test instruments and are
never used by the monitor.

The monitor puts a memo in front of every table: an answer depends only on the state,
the stored values the entry still reads, and the id if the entry reads it, so a repeated
question — typically a retry after a rejection — costs no solver call. Solver timeouts are
never remembered. `build(..., memo=False)` turns it off; `monitor.memo_stats()` counts hits.

## Objectives: can an action still happen, and how soon

An objective is a goal for the *rest* of a sequence, over its labels:

| Objective | Meaning |
| --- | --- |
| `Eventually(A)` | some compliant completion contains an `A` |
| `WithinK(A, k)` | some compliant completion has an `A` among its next `k` events |

Each gets its own `CoReach` table over the policy automaton x the objective automaton, built by the same construction as plain extendability. `examples/countdown.policy`
needs three `Step`s before a `Fire`, and a start colour other than `R`:

```python
from src.offlineProcessor.objective import Eventually, WithinK

monitor = build(policy, compiled,
                objectives=[Eventually("Fire"), *(WithinK("Fire", k) for k in range(6))])
monitor.deadline("s", "Fire", 5).k                  # 5: Start, Step, Step, Step, Fire
monitor.check_candidate(start_green)                # ACCEPT
monitor.deadline("s", "Fire", 5).k                  # 4
monitor.possible("r", Eventually("Fire"))           # False once slice r stored c = R

# Require a goal of a candidate: accepted only if a completion also meets it.
monitor.check_candidate(start_red, require=Eventually("Fire"))
#   REJECT_TEMPORAL at S5, E_OBJECTIVE_UNREACHABLE — though the policy alone allows it
```

`k` counts this sequence's events after the one being checked; `End` never counts.
Objectives name labels. To ask about an *action*, use `letters.action_objective(policy, A)`
(`Eventually(@A)`, `WithinK(@A, k)`): it reads `A`'s own labels, which identify it because
label names are unique — or, if an `A` event can carry none of them, a hidden `@A` label
that `letters.with_hidden_labels` declares and the formula never reads.

## Explaining a rejection

`build(..., explain=True)` attaches a `Feedback` to every temporal rejection. It is data;
`explain.to_json` and `explain.to_prose` render the same facts:

```python
monitor = build(policy, compiled, explain=True)     # SmallConfirm
rejected = monitor.check_candidate(big_transfer)    # Transfer(amount=5000, limit=1)
print(explain.to_prose(rejected.feedback))
```

```text
## Rejected event
Transfer(amount=5000, limit=1) [labels: Big, Transfer]

## Why
With amount = 5000 (set by this event), no compliant completion exists.

## This event would oblige
- Confirm

## Valid next actions now
- End

## When Transfer can still happen
Transfer is still possible now, e.g. Transfer(amount=1, limit=0) [labels: Big, Transfer].
```

What it contains, all from the configuration the slice is in:

- **the cause** — the letter the event produced (and, on the value only, the edge it took); at S5 the stored
  values that rule out every completion (an UNSAT core, each value marked *set by this event*
  or *stored earlier*; not yet minimised beyond one value);
- **what is owed** — actions and labels every completion must still contain, those none can,
  and the fewest events to a legal end (structural: sound, data-blind);
- **alternatives** — one accepted event per `(action, letter)`, ranked: the same action and
  letter with other values, the same action with another letter, other actions, `End`;
- **where the action can still go** — `NOW`, `IMPOSSIBLE`, `WITHIN d` with up to five paths
  of exactly `d` events (each step shown with its action *and* labels), or `LATER_THAN k_max`.

Every alternative and path is replayed concretely before it is shown, and a piece the
budget (`explain_budget_ms`) or the solver could not finish is listed as omitted, never
guessed. `monitor.would_accept(event)` gives the full decision without committing.

## Sequence ids and ending a sequence

Every event carries an `id`; events with the same id form one sequence, monitored
independently. Conditions can read that id as `id` — it is known from the first event, so it
needs no port and is not a register:

```text
event release[↑owner]()
  well_formed owner == id        // only the owner's own sequence may release it
```

A sequence ends itself with a local `End`, accepted only when it owes nothing:

```text
{"id": "1", "action": "open", "payload": {"file": "docs/a.py"}}   ACCEPT
{"id": "1", "action": "End"}                                       REJECT_END  (still owes a close)
{"id": "1", "action": "close", "payload": {"file": "docs/a.py"}}  ACCEPT
{"id": "1", "action": "End"}                                       ACCEPT      (sequence 1 is done)
{"id": "1", "action": "open", "payload": {"file": "docs/b.py"}}   ACCEPT      (a new sequence under id 1)
{"id": "1", "action": "End"}                                       REJECT_END  (it owes a close of docs/b.py)
```

After a local `End` the id can be reused: its next event starts a new sequence from the
initial state, with no registers bound, as a never-seen id would. A global `End` asks only
about sequences still open, including a reused id's new one.

## The policy language

```text
policy ConfirmHighTransfer {
  id : String
  sort Money = Real
  sort Channel = { Wire, ACH, Internal }

  register amount : Money
  register path   : String

  event Transfer[↓amount, ↓path](local limit : Money, local ch : Channel)
    well_formed amount > 0 and limit >= 0
                and ch in [Wire, ACH]
                and path in re"/accounts/[0-9]+/transfers"

  eventLabel Transfer[↓amount, ↓path]
    matches Transfer
    when true

  eventLabel HighValueTransfer[↓amount]
    matches Transfer
    when amount > limit

  event Confirmed[↑amount]()
    well_formed true

  eventLabel Confirmed[↑amount]
    matches Confirmed
    when true

  formula G(HighValueTransfer[↓amount] implies F Confirmed[↑amount])
}
```

`↓r` binds a write-once register, `↑r` reads one; both have the ASCII aliases `bind r` and
`use r`. `X` is strong next throughout.

Every policy declares its slice id, exactly once, as it declares its registers. `id : String`
is the plain id, read as `id` in any condition. A tuple id is the sequence's key and its
facts at once: `id : (owner : String, passengers : Int, tier : Tier)` (component names are
optional) gives each sequence one value per component, read by position as `id[0]`, `id[1]`,
... with the component's own sort, so `nonfree <= 2 * id[1]` is ordinary linear arithmetic.
The id is fixed by the sequence's first event, so it has no port and no register-mask bit
(it is a parameter of every table entry), and an explanation never offers a different value
for it. An event whose id does not fit the declaration is refused (`E_SLICE_ID`); in a JSON
trace a tuple id is an array, `"id": ["R1", 2, "gold"]`. Guards are quantifier-free: comparisons, membership
in a literal list, and full-match regular-expression membership for strings.

`End` is an ordinary proposition: a slice's trace is its event labels followed by one final
`{End}` letter, so `Terminal(q)` is `delta(q, {End})` being accepting, and the empty word is
not a trace. Temporal translation is delegated — Spot for the future fragment, MONA through
`ltlf2dfa` for pure-past subformulas — and steergen owns only the abstraction of a past
subformula to a fresh atom and the product that feeds its truth value back. Past and future
operators may nest either way: when a past operator contains a future one (`G(Pay implies
O(Approve and F Audit))`, see `examples/audited_approval.policy`), no past monitor exists
for the inner formula, so the whole formula is translated clause for clause into
first-order logic over positions and MONA builds its minimal DFA. All three routes are
checked against a direct finite-trace evaluator on exhaustive short traces, which is the
only check an external tool cannot perform for us.

Only **event labels** appear in the temporal formula, never raw event names. An event may
carry several labels — above, a transfer is always `Transfer` and additionally
`HighValueTransfer` when it exceeds the limit. An event with no label cannot be referred to
by the formula at all: its letter is empty. That is legal, for an action that is allowed
but never constrained, but it is usually an oversight, so it is a warning
(`W_EVENT_WITHOUT_LABEL`) that names the declaration to add.
