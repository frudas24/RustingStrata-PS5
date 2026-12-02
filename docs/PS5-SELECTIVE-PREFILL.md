# Selective prefill at 64K on PS5

`STRATA_PS5_EXPERIMENT_ATTN_RECENT` enables an approximate research path for R5-1024 with Q8 K/V. It retains the first 512 key positions and each query's recent causal window. The shader skips fully excluded tiles before loading them. The process preserves the complete KV allocation and uses full attention during decode. Earlier hidden states can still differ because prefill is approximate.

The physical campaign compares global attention with a 32,768-token recent window at 65,024 prompt tokens and 32 fixed decode steps. A 65,536-token window must reproduce the global FP32 baseline. The two runs per speed arm must reproduce their respective logits. The recall screen uses separate model processes and the same prompt across both arms. It asks for a deployment restriction, a Python identifier and a tool result inserted at approximately 4K, 16K and 30K in a prompt near 64K. Exact output matching on this fixture is a screening test. Promotion would also require multiple independent tasks and context depths, with checked positions, distractors and functional tool-use outcomes.

A query-aware selector is a separate candidate. QUEST estimates page relevance from the query and per-channel key extrema. Adaptation to prefill should account for the union of selected pages across the queries and heads sharing a tile. The selector's overhead, retained-page fraction and recall all need measurement. The static recent-window candidate establishes the performance and recall tradeoff before adding a selector. [QUEST paper](https://proceedings.mlr.press/v235/tang24l.html)

## Query-aware candidate

Set `STRATA_PS5_EXPERIMENT_ATTN_RECENT=16384` and `STRATA_PS5_EXPERIMENT_ATTN_OLD_PAGES=32` to use the separate R5 selection pipeline. The selector ranks complete historical pages of 256 tokens by the maximum sampled Q·K score across the live queries and heads in a workgroup. It samples four evenly spaced positions per page and uses the earliest position to break ties. The retained pages are visited in chronological order. The first two pages and the recent causal window remain available. The same K/V buffers are used, with no extra persistent cache allocation. The selector adds 3 KiB of declared workgroup storage for scores, ordering and membership.

This is an approximation with no learned indexer. It may miss a fact between sampled positions or favor pages that serve other queries in the same group. The physical campaign must establish whether the decrease in attended positions repays the page scoring, sorting and added workgroup storage. The control with a full window must produce exact FP32 identity before scoring narrower windows.

## Physical results

Qwen3.6-35B-A3B UD-Q2_K_XL ran on the PS5 with Vulkan, Q8 KV, R5-1024, R11 IQ32, 512-token chunks, MTP disabled and all 10,240 experts resident. Each throughput arm processed a 65,024-token prompt and 32 fixed output tokens with one repetition per arm in independent processes. The paired comparisons bracketed two candidate arms with global controls. Each campaign also included an extra full-window control.

| Candidate | Global prefill (tok/s) | Candidate prefill (tok/s) | Paired gain |
|---|---:|---:|---:|
| Fixed 32K window | 164.2–164.3 | 196.0 | +19.29–19.37% |
| Recent 16K and top 32 historical pages | 164.1–164.4 | 215.9–216.2 | +31.33–31.75% |

The global controls and the full-window controls matched bit for bit. The two repeats of each narrower candidate also matched each other. Narrower windows changed logits relative to global. The selected-page candidate produced 62.7–63.2 tok/s in fixed decode, compared with 62.5–63.0 tok/s in its global controls. Its experiment changes prefill only.

Two separate greedy requests tested the selected-page candidate against global attention. Each returned all three exact values. The second request also included three obsolete records, all excluded from both answers.

| Fixture | Prompt tokens | Global wall time | Selected-page wall time |
|---|---:|---:|---:|
| Deployment rule, symbol and tool result | 64,607 | 393.5 s | 300.7 s |
| Approved records with obsolete distractors | 64,688 | 394.5 s | 301.4 s |

The first fixture used record offsets near 4,088, 16,399 and 30,746 tokens in the user message. The second used offsets near 5,299, 24,706 and 39,655. The fixed-window candidate also passed the first fixture on retry, with 331.6 s against 393.7 s global. The original fixed-window recall attempt timed out during request preparation, before inference. The retry used tokenizer counts to place the records.

This passes the synthetic recall screen and shows a roughly 93-second saving on the tested cold requests. The full KV allocation remains resident. The two fixtures do not establish general agent quality or FP32 identity with global attention. Leave the serving default on global attention until held-out agent workloads and incremental prompt/caching behavior have been evaluated.

Evidence on the console under `~/rustingstrata-lab/`:

- `ps5-selective64/results-20261202T061438Z/` for the fixed-window campaign and recall retry.
- `ps5-selectpages64/results-20261202T065630Z/` for the selected-page campaign, request payloads and distractor fixture.
