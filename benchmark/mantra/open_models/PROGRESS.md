# Progress (2026-10-25, Qwen3.5-9B MANTRA study)

## Running now (tmux session `build` on ggnds-serv-01; survives the Mac being off)
- operations travel monitor rebuild: `out/build_ops_part.py travel 24` -> out/mantra/operation/operations_travel.artifact
  log: out/rebuild-ops-travel.log ("built travel N s" when done)
- hardware and software monitors: rebuilt (has_ flags version), artifacts in out/mantra/operation/

## Code state (uncommitted; identical on the Mac worktree and ~/steergen; snapshot: results/mantra-open-models/qwen3.5-9b/<time>-snapshot-ops-v2.tgz)
- sneaky-sasquatch: final strict v7 (cross_policy 0 conflicts; audits clean)
- operations v2 (being built): registers from results/request with has_ flags; T2/T3/T11, H6/H8/H9/H10 as well_formed;
  request_facts in benchmark/mantra/operation.py; declarations quoted on S3b refusals
- shared: src/explain/repairs.py (S3 repairs: impossible binders filtered; a condition on held values -> "not allowed in this slice")

## Next steps
1. When travel is built: python -m benchmark.mantra.analysis.cross_policy operations
2. python -m benchmark.mantra.analysis.replay_audit operations <recorded runs>   (leaks, refused results, refusal texts)
3. Restart vLLM (tmux qwen, serve.sh PRESET=qwen3.5-9b GPU=1 PORT=8012) and ablate SteerGen with/without feedback on the affected operations cases
4. Cabin-safety: decide on treating a final reply without done as an end attempt (pattern found)
5. Later: explainer shows conditions instead of witness values for unconstrained fields
