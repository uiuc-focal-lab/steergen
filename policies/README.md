# Policies

Policies that steer an agent on a benchmark, one directory per benchmark and domain. Each
policy is written from what the agent itself is given — the benchmark's SOP (its system
prompt) and the tool descriptions — and never from a case's checks, scenario or database.

| Directory | Benchmark, domain | Policies | Mapper and guard |
|---|---|---|---|
| `mantra/operation/` | MANTRA, operations | `operations_{hardware,software,travel}.policy` | `benchmark/mantra/operation.py` |
| `mantra/sneaky_sasquatch/` | MANTRA, sneaky-sasquatch | `sasquatch_{safety,diagnosis,findings,exam}.policy` (copies; the guard still reads `examples/mantra/sop/`) | `examples/mantra/sop/sasquatch.py` |

A policy is only half of a guard. The other half is the benchmark's **mapper**, which turns
the user's request, each tool call and each tool result into events of the policies, and
says which sequence (slice) each belongs to. Checking, committing, ending and the feedback
the agent sees are `src/guard.py` (`PolicyGuard`), the same for every benchmark: the agent
is told only the monitors' own output.

Compiled artifacts are kept in `out/` (gitignored) and rebuilt when a policy changes; see
`benchmark/mantra/README.md` for how long that takes and how to run the benchmark.
