# KV Offload: Turn-Segment Evaluation Plan

Status: measurement plan for the entry model in
[kv_offload_turn_segments.md](kv_offload_turn_segments.md). Results go in
§Results once the cluster run lands; no metrics are added to the engine.

## Workloads

| Trace | Purpose |
| --- | --- |
| Agentic multi-turn with router `kv_segment_ends` | The target case: a growing session, shared system prompt and tools. |
| Same trace, no hints | Local boundaries (`SegmentBoundaryIndex`) and hit-end boundaries only. |
| Sliding-window model, multi-turn | Windowed entries: `O(turns × W)` bytes, overlap duplication. |
| Mamba / linear-attention model, multi-turn | State entries at segment ends. |
| Single long prompts, no reuse | The known loss case for `turn`: one open segment, no boundaries to exploit. |

Run each trace at two to three context lengths, with the CPU tier alone and with
the filesystem secondary tier, at equal tiers' capacities.

## Settings

- `segment_boundaries: chunk` (baseline) and `turn`.
- `turn` needs a multi-chunk manager: CPU + LRU, or tiering whose every tier
  supports multi-chunk entries (filesystem tier).
- Keep `blocks_per_chunk`, tier capacities, GPU block count and request rate
  fixed across the two settings.

## Measurements

- Scheduler time in offload calls per step: lookup, `prepare_store`,
  `commit_hits`, `prepare_load`.
- Hit rate; partial-entry hits; recomputed tokens.
- Bytes stored per turn; duplicate bytes from overlapping windows; orphaned
  bytes (entries whose prefix is gone everywhere).
- File-tier `stat` calls per lookup (one per entry vs one per chunk).
- Hit rate of each request's last entry, which depends on output
  re-tokenizing identically.
- Share of last entries the finish drain stores.
- Peak and steady CPU-tier occupancy, resident and retained.

These are measurements of the two settings, not new engine metrics.

## Method

1. Replay one trace per run with a fixed seed and greedy sampling.
2. Record per-step scheduler timings with the engine's existing histograms; use
   an external trace harness for hit/recompute accounting.
3. Repeat each cell three times; report the median and the spread.
4. Compare `turn` against `chunk` on identical traces and capacities; report
   where `turn` loses (long prompts with no reuse, single-segment requests).

## Results

To be filled from the cluster runs. Report per workload and setting: hit rate,
recomputed tokens, bytes stored per turn, duplicate and orphaned bytes, scheduler
time per step, and file-tier `stat` calls.

## Known limitations

- ON_OVERWRITE entry ranges are not implemented (pending the ON_OVERWRITE
  change); `turn` is refused with ON_OVERWRITE until then.
- Single-chunk secondary tiers (P2P, object store, KVCR) keep `turn` refused
  under tiering; the filesystem tier supports it.
