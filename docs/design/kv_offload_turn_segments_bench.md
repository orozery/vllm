# KV Offload Turn Segments: Benchmark Plan

Companion to `kv_offload_turn_segments.md` (§6). It fixes, before any run, which
numbers have to move for the stack to count as a win, so the results cannot be
cherry-picked afterwards. Every claim has one workload, one metric, and a pass bar;
the guardrails are reported with the wins.

## 1. Claims and pass bars

| # | Claim | Workload | Metric | Pass bar |
| --- | --- | --- | --- | --- |
| C1 | Whole-entry eviction stops fragmented residency | `agentx_stress`, CPU-capacity sweep | TTFT p90; recomputed prefill tokens; offload reuse (load / store bytes) | `turn` beats `chunk` at every capacity below 2x the working set; target −30% TTFT p90 at 1x |
| C2 | Scheduler cost becomes per turn, not per block | `agentx_long` | EngineCore CPU seconds in offload code; lookup ms per lookup; req/s | target ≥5x less offload CPU at the longest context; req/s not lower |
| C3 | Windowed groups store only their window | `agentx_stress` on gpt-oss | store bytes per turn | windowed layers store at most turns × W tokens per session under `turn`, against `chunk`'s figure; TTFT p90 not worse |
| C4 | File-tier lookup is one `stat` per turn | `agentx_stress`, CPU + fs | `stat` calls per lookup; TTFT p90 on fs hits | `stat` calls ÷ (chunks per entry); TTFT not worse |
| C5 | Router hints beat local history, which beats nothing | `agentx_stress`, 1x | hit rate; TTFT p90 | `turn`+hints ≥ `turn`+local ≥ `chunk` |
| G1 | No cost when nothing is gained | `agentx_c8` (no pressure) | TTFT p50/p90, req/s | `chunk` within ±3% of main; `turn` within 5% |
| G2 | The `chunk` path is today's behavior | all workloads | every metric | `chunk` matches main within run-to-run noise |
| G3 | The expected loss is bounded | `long_single` (no reuse) | TTFT p90 | report it; `turn` may lose, by at most the cost of one recomputed segment per request |

C3 and C4 follow from the design and are checked, not hoped for; C1, C2, and C5
are hypotheses with targets. A missed target is reported as missed.

## 2. Harness

`~/.claude/skills/vllm-cluster-test/kvbench/` (`kvb_single.py` → `kvb_driver.py`),
the agentx multi-turn driver: sessions share one system prefix, turns within a
session are sequential, and TTFT is taken per turn. Driver options used here:

- `segment_hints`: sends `kv_transfer_params.kv_segment_ends` with the shared-prefix
  end and every earlier turn's prompt and request end, as a session-aware router
  would.
- `feed_output`: the next prompt contains the turn's real output token ids
  (`return_token_ids`), so the last entry of each turn can be hit.
- `profile_scheduler`: py-spy on EngineCore; reports CPU seconds in
  `kv_offload/` and `kv_connector/v1/offloading/`. Each run also reports
  `lookup_sync_ms_per_lookup` from `vllm:kv_offload_lookup_sync_delay_seconds`.

Every workload below sets `feed_output` and `profile_scheduler`. The stack
arms run the same image with the stack's `vllm/**.py` overlaid from the local
repository: `kvb_single.py --arm chunk|turn-local|turn-hints --local-rev <stack
sha> --overlay-base <image commit> --local-repo <stack worktree>`. The
`turn-hints` arm sets `segment_hints` on every workload.

## 3. Arms

All arms use one image, one model, TP, `gpu_memory_utilization`, and equal tier
capacity.

| Arm | Build | Config |
| --- | --- | --- |
| `none` | main | no offloading (reference only) |
| `main` | main | OffloadingConnector, CPU tier |
| `chunk` | the stack | `segment_boundaries: chunk` |
| `turn-local` | the stack | `segment_boundaries: turn`, no hints |
| `turn-hints` | the stack | `segment_boundaries: turn`, `segment_hints` on |

## 4. Workloads

```json
[
 {"kind":"agentx","name":"agentx_c8","prefix":8192,"turn_body":1024,"turns":6,
  "sessions":16,"conc":8,"osl":200},
 {"kind":"agentx","name":"agentx_stress","prefix":8192,"turn_body":4096,"turns":6,
  "sessions":32,"conc":32,"osl":200},
 {"kind":"agentx","name":"agentx_long","prefix":32768,"turn_body":2048,"turns":20,
  "sessions":32,"conc":32,"osl":200},
 {"kind":"serve","name":"long_single","body":65536,"prefix":0,"osl":256,
  "prompts":64,"conc":16}
]
```

Add `"feed_output": true, "profile_scheduler": true` to each agentx entry, and
`"segment_hints": true` for the `turn-hints` arm. `agentx_long` ends near 76k
tokens per session, so the model needs `max_model_len` ≥ 80k.

**Capacity sweep (C1).** Working set = sessions × final context × KV bytes per
token. Run `agentx_stress` with a CPU tier of 0.25x, 0.5x, 1x, and 2x the working
set. The headline is the curve: per-block eviction should be worst where capacity is
short, which is where whole-entry eviction should win most.

**Models.** A full-attention model at TP=2, the bake-off's Qwen3.8-27B on H100, for
C1, C2, C4, C5, and the guardrails. gpt-oss for C3, since half its layers use a
128-token sliding window.

## 5. Micro-benchmark (C2, no GPU)

A scheduler-only driver for `CPUOffloadingManager` with synthetic chained keys: one
request-step of lookup, store, completion, and eviction under a full tier, at
contexts of 8k, 32k, and 128k tokens and 1, 4, and 16 entries per turn. Report µs per
request-step for `chunk` and `turn`. It runs in the CI image on a CPU pod and
isolates the scheduler claim from GPU noise. An earlier segment-walk prototype of
the same lookup measured 3–5x.

## 6. Reporting

- One table per claim: arm × metric, the median of 3 runs, with the run-to-run
  spread.
- Per-turn TTFT curves (`per_turn`) for `agentx_stress` at 1x: this is where
  fragmentation shows.
- The capacity sweep as one chart: TTFT p90 against capacity, one line per arm.
- The guardrails beside the wins, with any regression named.
- Each cell states its image, overlay, node, and tier size, and confirms its pods
  were deleted.

## 7. When each claim can run

| Claim | Needs |
| --- | --- |
| Micro-benchmark | PR 3 |
| C1, C2, G1–G3 | PR 4 (`turn-local` needs PR 4b) |
| C3 | PR 5 |
| C4 | PRs 6 and 7 |
| C5 | PRs 4 and 4b |

`main` and `none` can run now, to fix the baseline and the noise band for G1 and
G2.
