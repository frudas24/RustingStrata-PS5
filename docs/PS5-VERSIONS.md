# PS5 version history (R1 → R15-Final)

This is the round-by-round record the [README](../README.md) used to carry inline. It grows with every round, so it
lives in its own document and the README keeps a pointer: a new round extends this page, not the front page.

The tables run to **R15-Final** (`4f78592`), the tip of `main`. R13-Launch2 is where this history was extracted; R14,
R14-Audit, R14-Launch, R14-Launch2, R14U1, R15, R15-Audit, R15-Launch and R15-Final have been folded in since, each with
its own document, branch and tag.

Each per-version document — not this page — is the acceptance criteria for its round: it states its contracts, its
switches and its own limits.

## The last round recorded here

**R15-Final** (`4f78592`) is the last round recorded here: R15-Launch (`d9ca0a0`) on R15-Audit (`de497d6`) on R15
(`560df32`), which sits on R14U1 (`f676a15`), the R14 chain — R14-Launch2 (`a4e95a3`) on R14-Launch (`0531e8f`) on
R14-Audit (`1884ffa`) on R14 (`e7cb297`) — and, beneath it, R13-Launch2 (`dc90fef`) and the eleven rounds before it.

R14 is the dense Q5_K/Q6_K round: the 32- and 64-position dense shaders that already existed in R2 and R7 are selected
for dense Q5_K and Q6_K only, and `--fixed-decode` with `--fixed-logits` turns decode into prescribed work with a full
FP32 dump, so two arms can be compared on identical tokens instead of on free generation. Its three follow-ups are
defensive, not candidates: R14-Audit (a context bound and KV reservation on the shared greedy path, a comparator that
rebuilds the whole top-5 instead of trusting a claimed maximum, natural-generation prompt and vocab identity, exclusive
reservation of the output paths, per-format dense/FP16 dispatch markers), R14-Launch (a staged KV resize published only
after every copy and wait, and a bench-to-quality cross-check that makes the two arms certify each other) and
R14-Launch2 (a failed flush retains its Vulkan allocation instead of retiring it, never-submitted command buffers
freed, host writes rejected while a graph is recording, the F16 subnormal reference corrected). R14U1 then ports
upstream 1.4.4 selectively — chat and serving compatibility, cgroup RAM detection, a conservative dense LoRA preflight,
NVRTC search paths — and explicitly refuses the automatic Vulkan FP16 fallback, the `MemAvailable` preload, Bonsai 2,
GigaChat4, PLE/QSA vision, slot persistence and the HIP/CUDA routes.

R15 is the residency round, and it is an experiment contract rather than a speedup: `full`, `mailbox` and `partial`
placement become explicit and a pool cap becomes selectable, so full-fast, full-mailbox and partial can be told apart
before anyone touches arithmetic; `INCONCLUSIVE: RESIDENCY_UNAVAILABLE` and `INCONCLUSIVE: RESIDENCY_MISMATCH` are valid
outcomes, not failures to hide. Its three audits harden that contract: R15-Audit (checked pool arithmetic, typed
heap-budget errors preserved across candidate heaps, whole-layer first-fit reconstructed in Python, CPU expert/token
pairs counted after the worker), R15-Launch (hits plus misses must equal decode-path tokens × MoE layers × top-k, the
mailbox is read only after a completed forward whose token count agrees, repeat checks bound to the verified dump's
hash, strict R15 refuses prompt-cache reuse and smaller-chunk retries) and R15-Final (per-step FP32 row hashes across
repetitions, because `+0.0` and `-0.0` had passed whole-dump equality; evidence closure bound to SHA-256 and file
identity; recursive rejection of duplicate JSON keys; the mailbox bulk read using the already checked token count).
Every R14 and R15 flag is off by default, R4 stays quarantined, multi-device batching and upstream's relaxed MoE test
tolerances stay deferred, and **no new physical performance is claimed here**: the measured table in the README is
still R1's, and the 8K/32K/64K IQ32 figures quoted there are physical **R11**. See [PS5-R14.md](PS5-R14.md),
[PS5-R14-AUDIT.md](PS5-R14-AUDIT.md), [PS5-R14-LAUNCH.md](PS5-R14-LAUNCH.md), [PS5-R14-LAUNCH2.md](PS5-R14-LAUNCH2.md),
[PS5-R14U1.md](PS5-R14U1.md), [PS5-R15.md](PS5-R15.md), [PS5-R15-AUDIT.md](PS5-R15-AUDIT.md),
[PS5-R15-LAUNCH.md](PS5-R15-LAUNCH.md), [PS5-R15-FINAL.md](PS5-R15-FINAL.md) and
[PS5-R15-FINAL-AGENT.md](PS5-R15-FINAL-AGENT.md) for exact evidence, scope and gates. The R10–R13 chain keeps its own
documents, listed at the end of this page and described row by row below.

## What the fork adds, round by round

- **PS5 versions R2–R6**, each one behind its own default-off switch and with its own document: wave32 quantized
  kernels (R2), immutable GGUF host-pointer import (R3), adaptive heterogeneous MoE prefill (R4), tiled long-context
  attention prefill with independent K/V pair loads (R5), and the bounded autotuner, dispatch telemetry and PGO
  toolchain (R6). The version table below.
- **Five later deltas, R7 to R9**, also default-off: the two shader fixes ported from a physical R6 campaign plus
  optional Vulkan counters and an experimental dense64 GEMM (R7); opt-in F16C and BF16 CPU kernels with a one-row GPU
  MoE trace (R7-V1, R7-V2); a deliberately slow routed-arithmetic oracle that tests what Vulkan actually computes (R8);
  and a matched single-expert causal replay (R9). None of them promotes anything: R4's hybrid scheduler and the
  file-backed import stay quarantined behind an explicit research switch, and every number they report comes from their
  authors' environment, not from this console.
- **Research deltas R10 to R13**, all default-off: controlled identical-write routing with a frozen route tape plus a
  F16 tail on the Venus kernels (R10); routed IQ32 GPU GEMM with IQ CPU contract candidates and GEMV/down
  register-pressure screens (R11); routed IQ3_XXS/IQ4_XS integer tiles at 32 and 64 positions with a research-only
  boundary trace (R12); and IQ lookup-table locality, where the 512-entry IQ2_XS grid is cached once per group in LDS
  and the existing IQ3_XXS/IQ4_XS shared tables are enabled in PS5-only routed variants, with `MEM_TRACE` and
  `QUANT_TRACE` diagnostics (R13). Five audit passes sit under them: R11U1-Audit (atomic expert dedup, bounded GGUF
  metadata recursion, validated KLD payloads and telemetry), R12-Audit (checked dispatch dimensions and typed buffer
  ranges, the incomplete-Q8-subgroup fallback, a dense non-routed reference per case, causal evidence bound to the
  tracked row), R13-Audit (FP16 alignment and stride, Q8 key invalidation, poisoned parity targets, per-format markers,
  pooled performance gates), R13-Launch (Q8 keys across graph boundaries, tile-only comparison, independent batch
  verifier, exact test counts) and R13-Launch2 (rejected graph transitions that must not mutate anything). Nothing here
  is promoted: R13's own document asks for measure-before-adopt and freezes the line until the physical campaign runs,
  R12's cited physical numbers are R11's, and all of them come from their authors' console, not from this one.
- **Dense and residency rounds R14 to R15-Final**, all default-off: dense Q5_K/Q6_K tile selection on top of the
  existing R2/R7 shaders with fixed-work decode and full FP32 logit dumps (R14), the same round hardened end to end
  (R14-Audit, R14-Launch, R14-Launch2), a selective port of upstream 1.4.4 that is neither a merge nor a version bump
  (R14U1), and explicit `full`/`mailbox`/`partial` expert residency with a selectable pool cap so placement becomes a
  controlled variable instead of an accident (R15), plus the three audits that turn its evidence into a contract
  (R15-Audit, R15-Launch, R15-Final). None of them is promoted and none of them measured anything on the console: the
  R14 docs argue from a physical R13 report, R15's hypothesis is an association it explicitly refuses to call a cause,
  and the missions that would settle both are written as launch scripts and have not run.

## PS5 versions R1–R15-Final

| version | tag | what it adds | opt-in switches |
|---|---|---|---|
| R1 | `ps5-r1` | the base port: opt-in Vulkan PS5 profile with separate local/GTT budgets and a `MemAvailable` reserve, direct `HOST_VISIBLE`/`HOST_COHERENT` uploads, F16→F32 streaming through 4 MiB scratch, AVX2 Q8_K fusion, `tools/ps5/` | `STRATA_PS5`, `STRATA_PS5_GTT`, `STRATA_PS5_DIRECT`, `STRATA_PS5_HOST_RESERVE_MB` |
| R2 | `ps5-r2` | wave32 quantized kernels: optional 64/128-thread `gemv_q` and `moe_gemv_q` workgroups, 32×64 `gemmi_dp_ps5_32` small INT8 GEMM tile; Cargo feature `ps5-r2` builds five extra shader variants with `glslc` and validates them with `spirv-val` | `STRATA_PS5_GEMV_WG`, `STRATA_PS5_SMALL`, `STRATA_PS5_SMALL_GEMM`, `PS5_R2_BUILD` |
| R3 | `ps5-r3` | experimental immutable GGUF host-pointer import over `VK_EXT_external_memory_host`, with `weights::cold` skipping imported ranges | `STRATA_PS5_ZERO_COPY`, `STRATA_PS5_ZERO_COPY_MB` (512) |
| R4 | `ps5-r4` | adaptive heterogeneous MoE prefill: each layer's missed experts split between GPU, half and CPU arms by a bounded EWMA policy instead of staging every miss | `STRATA_PS5_SCHED`, `_SCHED_LOG`, `_SCHED_MAX_ROWS`, `_SCHED_SCRATCH_MB` |
| R5 | `ps5-r5` | tiled long-context attention prefill (`attn_prefill_ps5.comp`, 1/2/4 KiB K/V tiles, sliding-window start bound) and paired KV loads | `STRATA_PS5_ATTN_WG`, `STRATA_R5_WG` |
| R6 | `ps5-r6` | bounded autotuner (`autotune-r6.py`), dispatch telemetry and the PGO/probe toolchain | `STRATA_PS5_R6` |
| R6U1 | `ps5-r6u1` | 1.4.0 merged onto R6: upstream's independent K/V formats, split-K GEMM, dynamic KV growth, new architectures; PS5 path kept and gated | same as R1–R6; `STRATA_PREFILL_PROTECT` now off |
| R7 | `ps5-r7` | evidence-driven delta from a physical R6 campaign: merge guard for empty attention and an atomic OR on the MoE miss flag in the mixed-KV shaders, R4 hybrid and the file import forced behind an explicit research switch, optional Vulkan counters and token timing, experimental dense64 GEMM (dense128 stays the default) | `STRATA_PS5_R4_RESEARCH`, `STRATA_PS5_R7_GEMM_TILE`, `STRATA_R7_VK_TRACE`, `STRATA_VK_PROF`, `STRATA_R7_TOKEN_TIMING` |
| R7-V1 | `ps5-r7-venus` | "Venus" CPU kernels: F16C+FMA 3x4 GEMM and single-token matvec, plus a diagnostic trace of exactly one real GPU-routed MoE row with a CPU cross-feed | `STRATA_PS5_VENUS_F16`, `STRATA_PS5_VENUS_MATVEC`, `STRATA_PS5_VENUS_LOG`, `STRATA_PS5_VENUS_TRACE=layer:position:rank`, `STRATA_PS5_VENUS_TRACE_VALUES` |
| R7-V2 | `ps5-r7-venus-v2` | native BF16 CPU GEMV for exact 2-byte rows, and an independent BF16/F16 parity harness over real Qwen3-0.6B weights; needs a GGUF converted with `--outtype bf16` | `STRATA_PS5_VENUS_BF16` |
| R8 | `ps5-r8` | routed-arithmetic contract investigation: a deliberately slow CPU oracle that follows Vulkan's own type/column selection, route-aware gate/up/down probes, and a guarded four-arm campaign; an accuracy experiment, never a production path | `STRATA_PS5_R8_CONTRACT`, `STRATA_R7_R4_STAGE_PROBE`, `PS5_R8_TIMEOUT` |
| R9 | `ps5-r9` | matched single-expert causal replay: replaces exactly one GPU-routed expert row just before the Vulkan combine, reads the combined row back, and fails closed on a missing target or a mismatch | `STRATA_PS5_R9_MODE` (`shadow`, `legacy`, `contract`), `PS5_R9_LAYER`, `PS5_R9_POS`, `PS5_R9_TOKEN`, `PS5_R9_RANK` |
| R10 | no tag — use the branch `ps5/r10` | identical-write (sham) control, a frozen route tape replayed into prefill, and the Venus F16 tail | `STRATA_PS5_R10_ROUTES` (`record`, `replay`), `STRATA_PS5_R10_ROUTE_FILE`, `STRATA_PS5_VENUS_TAIL` |
| R11 | `ps5-r11` | routed IQ32 GPU GEMM, IQ CPU contract candidates (IQ2_XS SIMD, IQ3_XXS/IQ4_XS Q8-32) and GEMV/down register-pressure screens | `STRATA_PS5_R11_IQ32`, `STRATA_PS5_R11_IQ_F16`, `STRATA_PS5_R11_IQ_Q32`, `STRATA_PS5_R11_LOG`, `STRATA_PS5_R11_PROFILE`, `STRATA_PS5_R11_GEMV_RPW`, `STRATA_PS5_R11_DOWN_RPW` |
| R11U1 | `ps5-r11u1` | selective upstream 1.4.1: backend fixes byte for byte, a bounds-checked `expert_cache::layer`, and the PS5 quarantine of the batch CPU-miss path | `STRATA_PS5_U1_BATCH_LOG` (diagnostic only) |
| R11U1-Audit | `ps5-r11u1-audit` | defensive pass: atomic expert dedup with a per-slot fallback, bounded GGUF metadata recursion with validated arrays, KLD/NLL validation, telemetry parsing, causal evidence bound to coordinates and stage widths | none added; the dedup and Q8 changes alter behaviour where the old paths were wrong |
| R12 | `ps5-r12` | routed IQ3_XXS/IQ4_XS integer tiles at 32 and 64 positions with the 128-position tile list left immutable, plus a research-only full-chunk FP32 boundary trace | `STRATA_PS5_R12_IQ_INT_TILE=32\|64`, `STRATA_PS5_R12_BOUNDARY_TRACE` (requires R10), `PS5_R12_BOUNDARY_TRACE` in the harness |
| R12-Audit | `ps5-r12-audit` | dispatch and typed-range preflight against the device limits, incomplete-Q8-subgroup fallback to the F16 route, dense non-routed reference per case, shell gates that can no longer pass on a leaked marker, stricter KLD/NLL and telemetry | none added; shapes divisible by 128 but not 256 now take F16 |
| R13 | `ps5-r13` | IQ lookup-table locality: the 512×`uint64` IQ2_XS grid cached once per group in LDS for the R11 IQ32 kernel, and the existing IQ3_XXS grid plus the IQ4_XS packed two-nibble table enabled in PS5-only integer tiles; four new `*_lut` shader variants behind `ps5-r2`; checked allocation-size alignment; `MEM_TRACE` (bound allocation types, heaps, flags and host memcpy per role) and `QUANT_TRACE` (Q8 hits/misses and batched FP16 fallback) | `STRATA_PS5_R13_LUT=off\|iq2\|int\|all`, `STRATA_PS5_R13_MEM_TRACE`, `STRATA_PS5_R13_QUANT_TRACE` |
| R13-Audit | `ps5-r13-audit` | defensive pass: 16-byte alignment and stride checks on the FP16 GEMM with checked dense spans, Q8 cache key invalidated before a re-allocation or a failed quantization, NaN-poisoned parity targets compared against the dense non-routed oracle, per-format routed markers rejecting mixed geometries, seven-record LDS preflight, pooled and per-pair ≥3% with ≥95% worst shape, swap fingerprint in the telemetry | none added; an additional allocation-lookup cost has to be measured, and the R6 fingerprint files need regenerating for the new schema |
| R13-Launch | `ps5-r13-launch` | launch gate: Q8 keys invalidated at graph boundaries including replay and a discarded recording, scratch growth rejected while recording and forcing re-record afterwards, `--lut off --base-tile 0 --tile 32\|64` for the case where R12 wins and every LUT loses, `verify-r11u1-batch.py` as an independent batch verifier, positive exact test counts instead of trusting Cargo's exit code, R7 and graph regressions ahead of the 9 072 parity cases | none added; two extra mutex acquisitions per graph boundary and a re-record on scratch growth can cost time |
| R13-Launch2 | `ps5-r13-launch2` | state transitions: `graph_drop`/`graph_clear` rejected inside a recording or a batch with the map entry removed only after a successful `flush`, `dtoh` rejected before any command is recorded in a graph or batch, nested batch rejected before the outer flag changes, nested graph rejected before the enclosing Q8 keys are invalidated, partially overlapping intra-buffer `dtod` rejected (identical regions are no-ops) | none added; previously accepted unsupported calls are now rejected, and `dtod` is not a `memmove` |
| R14 | `ps5-r14` | dense Q5_K/Q6_K tiles: the 32- and 64-position dense shaders that already existed in R2/R7 are selected for dense Q5_K and Q6_K only (Q8_0 untouched, cooperative/routed/FP16 paths keep their selection), with z=1 and no split-K; plus `--fixed-decode` (exactly `tg` prescribed continuation tokens from the same tokenized sequence, no EOS stop, predictions must match across arms) and `--fixed-logits` (full FP32 dump after prefill and every forced step, exact byte length and SHA-256). Research only: physical shader identity and any speedup are unproven | `STRATA_PS5_R14_DENSE_TILE=0\|32\|64`, `STRATA_PS5_R14_DENSE_TYPE=q5\|q6\|both` |
| R14-Audit | `ps5-r14-audit` | launch hardening: the shared greedy path gains the context bound and `kv_need` reservation that `step` and `verify_run` already had, the FP32 comparator rebuilds all five IDs and logprobs with FP64 summation and `total_cmp` tie ordering instead of trusting a claimed maximum, natural generation gets prompt IDs and vocabulary bounds, output paths are reserved exclusively, dense Q5/Q6 and FP16 fallback markers are recorded in a per-device atomic bitset, model/shard/binary stat identities are checked around each child, and the dense parity shell rejects duplicate Cargo results and malformed LDS lines | `STRATA_PS5_R14_TRACE=1` (set by the R14 executors) |
| R14-Launch | `ps5-r14-launch` | dynamic KV resize reordered — validate and allocate every replacement, sync, retire graphs with the old buffers alive, copy, sync, then publish buffers and capacity — so a failed step before publication leaves the old state intact; an optional quality `--bench-reference` that replays the original A/B/B/A records, settings, identities, prompt, prescribed tokens, predictions and top-5, and sets `greedy_cross_validated` only afterwards; an ignored physical two-slot KV growth test | none added; `--bench-reference DIR` and `test-r14-audit.sh --kv-growth` are the new entry points |
| R14-Launch2 | `ps5-r14-launch2` | conservative retirement: a failed `flush` retains the Vulkan allocation, device reference and imported host pages and prints a marker instead of retiring (an intentional leak — stop and restart the process), never-submitted command buffers are freed on failed `begin`/`end`, `htod` is rejected while a graph records before `step_pos` moves, KV slot indices are validated and shrinking with `keep=true` is rejected, the raw-logits hash covers the bytes actually checked with before/after identity, and the `f16tz` subnormal reference now corrects to signed zero | none added; retirement failure, partially recorded operations and KV shrink-with-keep are now rejected |
| R14U1 | `ps5-r14u1` | selective upstream alignment with 1.4.4 — not a merge and not a version bump: developer-role and Qwen thinking mapping, Messages API thinking blocks and streaming signatures, `/props` under the existing auth plus cgroup RAM detection, a conservative dense LoRA preflight with independent parallel rows keeping the fork's FP32 accumulation, and NVRTC search paths. Refused on purpose: the automatic Vulkan FP16 fallback, the `MemAvailable` preload, Bonsai 2 PTQ1_0, GigaChat4, PLE/QSA vision, slot persistence, the integer-trellis default and the HIP/CUDA routes | none added; the LoRA guard and cgroup RAM detection change behaviour where they apply |
| R15 | `ps5-r15` | controlled MoE residency: exact full placement on the fast path, the same placement forced through the mailbox, or an explicit partial budget — plus a cap that groups whole layers of equal slot size into logical pools — so placement becomes a variable before arithmetic is touched; allocation plan and residency records carry exact bytes, pool geometry and device-table readback at both boundaries; `INCONCLUSIVE: RESIDENCY_UNAVAILABLE` and `INCONCLUSIVE: RESIDENCY_MISMATCH` are valid outcomes | `STRATA_PS5_R15_RESIDENCY=full\|mailbox\|partial`, `STRATA_PS5_R15_POOL_MB=512\|1024\|2048`, `STRATA_EXPERT_MB` (explicit partial budget) |
| R15-Audit | `ps5-r15-audit` | defended residency contract: unsupported regimes, MTP/ngram, R4 prefill and a pool cap without a regime rejected before the loader can adjust them; checked slot size, count and byte bounds, exact integer proportional capacity and ownership validated in both directions before readback; typed heap-budget rejections preserved across candidate heaps and one failed probe is not an allocation failure; whole-layer first-fit geometry reconstructed in Python; CPU expert/token pairs counted after the worker and before DONE; evidence and input identity validated around comparisons | none added; a pool cap without a regime and an all-zero placement are now errors |
| R15-Launch | `ps5-r15-launch` | exact causal coverage: `prefill_pairs`/`decode_tokens`/`top_k` require hits + misses to equal decode-path tokens × MoE layers × top-k with one top-k across arms; the mailbox is read only after a completed forward whose REQ and token count agree, with unique in-range experts matching host placement and DONE checked for rows with misses; repeat and row-difference checks bind to the SHA-256 of the already verified logits; strict R15 refuses prompt-cache reuse and automatic smaller-chunk retries; the buffer-retirement marker outranks a missing residency record | none added |
| R15-Final | `ps5-r15-final` | launch freeze: strict R14 quality compares per-workload, per-step FP32 row hashes across repetitions because a `+0.0`/`-0.0` repeat had passed whole-dump equality; log and JSON inspections bind to SHA-256 and file identity, revalidated before success, with `artifact_sha256` emitted for successful strict and causal campaigns; duplicate JSON keys are rejected recursively in all three residency records; the mailbox bulk read uses the token count that was already checked and rechecks REQ/NTOK after a fence | none added; strict bench references produced before this round must be rerun, and legacy references are unchanged |

The chain is cumulative in code but not in evidence: R11U1 through R13-Launch2 were each prepared without a toolchain or
a console, and R14 through R15-Final were prepared with a real offline compiler but **no Vulkan device and no console** —
so validate any of them in a separate worktree before adopting anything. R13's launch document froze the line until the
physical campaign came back and the R14 documents inherit that freeze; R15 then turns it into its subject, because one
of 152 full-resident 64K runs lost 1 026 of 10 240 experts after a heap-budget rejection, fell back about 10 % and
changed four forced-decode predictions — an association its own document refuses to call a cause. What did reach a
console is the physical **R11** campaign, now archived in
[validation-r12/physical-r11-results.md](validation-r12/physical-r11-results.md) — its IQ32 runs at 8K, 32K
and 64K completed, and its combined arm is recorded `NOT_RUN_NO_COMPATIBLE_FINALISTS`. Earlier checkpoints remain
reconstructible.

Per-version documentation: [PS5.md](PS5.md) (R1), [PS5-R2.md](PS5-R2.md),
[PS5-R3.md](PS5-R3.md), [PS5-R4.md](PS5-R4.md), [PS5-R5.md](PS5-R5.md),
[PS5-R6.md](PS5-R6.md), [PS5-R6U1.md](PS5-R6U1.md), [PS5-R7.md](PS5-R7.md),
[PS5-R7-VENUS.md](PS5-R7-VENUS.md), [PS5-R7-V2.md](PS5-R7-V2.md), [PS5-R8.md](PS5-R8.md),
[PS5-R9.md](PS5-R9.md), [PS5-R10.md](PS5-R10.md), [PS5-R11.md](PS5-R11.md),
[PS5-R11U1.md](PS5-R11U1.md), [PS5-R11U1-AUDIT.md](PS5-R11U1-AUDIT.md),
[PS5-R12.md](PS5-R12.md), [PS5-R12-AUDIT.md](PS5-R12-AUDIT.md), [PS5-R13.md](PS5-R13.md),
[PS5-R13-AUDIT.md](PS5-R13-AUDIT.md), [PS5-R13-LAUNCH.md](PS5-R13-LAUNCH.md),
[PS5-R13-LAUNCH2.md](PS5-R13-LAUNCH2.md), [PS5-R14.md](PS5-R14.md), [PS5-R14-AUDIT.md](PS5-R14-AUDIT.md),
[PS5-R14-LAUNCH.md](PS5-R14-LAUNCH.md), [PS5-R14-LAUNCH2.md](PS5-R14-LAUNCH2.md), [PS5-R14U1.md](PS5-R14U1.md),
[PS5-R15.md](PS5-R15.md), [PS5-R15-AUDIT.md](PS5-R15-AUDIT.md), [PS5-R15-LAUNCH.md](PS5-R15-LAUNCH.md),
[PS5-R15-FINAL.md](PS5-R15-FINAL.md) and [PS5-R15-FINAL-AGENT.md](PS5-R15-FINAL-AGENT.md), each with its contracts,
its flags and its own limits.

## Branches and tags

| ref | what it is |
|---|---|
| `main` | **R15-Final**, `4f78592`; every round on this page is an ancestor of it |
| `ps5/r10`, `ps5/r11`, `ps5/r11u1`, `ps5/r11u1-audit`, `ps5/r12`, `ps5/r12-audit` | one branch per later delta, each merged fast-forward into `main` and each with its own document; the four latter ones carry tags `ps5-r11u1`, `ps5-r11u1-audit`, `ps5-r12` and `ps5-r12-audit`, while R10 has **no tag** — rebuild it from `ps5/r10` (`51b1d46`) |
| `ps5/r13`, `ps5/r13-audit`, `ps5/r13-launch`, `ps5/r13-launch2` | the R13 chain, each step merged fast-forward into `main` with its own document and its own tag (`ps5-r13` `edd694a`, `ps5-r13-audit` `7fbdc6d`, `ps5-r13-launch` `2c57ece`, `ps5-r13-launch2` `dc90fef`) |
| `ps5/r14`, `ps5/r14-audit`, `ps5/r14-launch`, `ps5/r14-launch2` | the R14 dense chain, each step merged fast-forward into `main` with its own document and its own tag (`ps5-r14` `e7cb297`, `ps5-r14-audit` `1884ffa`, `ps5-r14-launch` `0531e8f`, `ps5-r14-launch2` `a4e95a3`) |
| `ps5/r14u1` | the selective upstream 1.4.4 alignment, merged fast-forward, tag `ps5-r14u1` (`f676a15`); it is neither a merge of upstream nor a version bump |
| `ps5/r15`, `ps5/r15-audit`, `ps5/r15-launch`, `ps5/r15-final` | the R15 residency chain, each step merged fast-forward into `main` with its own document and its own tag (`ps5-r15` `560df32`, `ps5-r15-audit` `de497d6`, `ps5-r15-launch` `d9ca0a0`, `ps5-r15-final` `4f78592`) |
| `ps5-r1` … `ps5-r6` | one tag per PS5 version; each checkpoint stays reconstructible without being re-derived |
| `ps5-r6u1` | the R6U1 merge (annotated) |
| `ps5-r7`, `ps5-r7-venus`, `ps5-r7-venus-v2`, `ps5-r8`, `ps5-r9` | one tag per later delta, each with its own branch (`ps5/r7` … `ps5/r9`) and its own document; they arrived as git bundles and were merged fast-forward, so their commit hashes are the authors' |
| `feat/expert-cache-prefill-protect` | `b7b832b`, the prefill-protect change alone (the upstream PR branch, pushed as `upstream/pr-108`), kept free of the PS5 port so the PR does not carry it |
| upstream source archives | `260a11c9` (1.4.0), R6U1 merge base; `956904f` (1.4.1), R11U1 comparison target; `639d4fd` (after 1.4.4, `0d1db60`), R14U1 comparison target |

The tags above rebuild any earlier point (`git switch --detach ps5-r3`, `bash tools/ps5/build.sh`, measure).

## Switch semantics

Every R2–R15 switch is off by default — most later ones are read only as the literal `1`, with these exceptions:
`STRATA_PS5_R9_MODE` takes `shadow`, `legacy` or `contract` and is off when empty, `STRATA_PS5_R12_IQ_INT_TILE` takes
`32` or `64` and falls back to off on any other value, `STRATA_PS5_R13_LUT` takes `iq2`, `int` or `all` and is off when
unset or set to anything else (IQ2 needs `STRATA_PS5_R11_IQ32=1`), the R11 register-pressure screens
(`STRATA_PS5_R11_GEMV_RPW`, `STRATA_PS5_R11_DOWN_RPW`) accept only `0/1/2/4/8`, `STRATA_PS5_R14_DENSE_TILE` takes
`0/32/64` and aborts on anything else (`STRATA_PS5_R14_DENSE_TYPE` takes `q5`, `q6` or `both` and is inert at tile 0),
and the R15 residency triple is explicit or absent: `STRATA_PS5_R15_RESIDENCY` takes `full`, `mailbox` or `partial`
and aborts on an unknown value, absence meaning the untouched legacy path; `STRATA_PS5_R15_POOL_MB` takes `512`, `1024`
or `2048` and is rejected without a regime, and `partial` additionally demands a positive `STRATA_EXPERT_MB` below the
full byte count. A plain build is therefore R1 behaviour plus upstream. `STRATA_SCALAR` overrides the new F16/BF16 CPU
kernels, `STRATA_PS5_R4_RESEARCH=1` is still required to touch the quarantined R4 hybrid scheduler and the file-backed
import, and `STRATA_PS5_R12_BOUNDARY_TRACE=1` is a research-only tracer: it refuses to run unless `STRATA_PS5_R10_ROUTES`
is `record` or `replay` on a single-device R9 prefill, it is enabled only in the instrumented arms of `test-r10.sh`, and
its timings are not benchmarks. R13's LUT selector needs the `ps5-r2` shaders, a wave32 non-cooperative device and a
reported 64 KiB of LDS; below that, or when the specialized pipeline exceeds the real limit, dispatch falls back to the
exact corresponding non-LUT kernel rather than to another contract, and `STRATA_PS5_R13_MEM_TRACE` /
`STRATA_PS5_R13_QUANT_TRACE` are diagnostics that must not be left on for a timed run. R14's dense selector also needs
the `ps5-r2` shaders, a wave32 non-cooperative device and the PS5 profile, rejects conflicting R2/R7 dense flags, and
`STRATA_PS5_R14_TRACE=1` is a campaign marker set by the R14 executors — a legitimate FP16 fallback makes that campaign
inconclusive rather than passing. R15's strict regimes require PS5 Vulkan, fixed expert placement, one device, no MTP or
ngram speculation and no R4 prefill; a retirement-failure marker means stop and restart the process, never retry.

## Validation status

R15-Final: the offline chain runs and passes — `check-r15.py` (15 cases, including duplicate JSON keys, a signed-zero
repeat divergence and a mutated already-inspected result) and 21 selected `check-r14.py` cases, with the full R14 suite
left for the console. The inherited gates below were re-run in the authors' environments with a real offline Rust
1.100.0, but **nothing about R14 or R15 has been compiled on the console, validated as SPIR-V on the device or
measured**: the 498-geometry dense parity arms, the KV growth and context-limit tests, the FULL/MAILBOX/PARTIAL arms, the
pool-capacity and allocation-parity probes, the 64K quality and performance runs and fat LTO are all pending. The
archived R11 physical campaign is still the newest console evidence in the tree. The bullets below describe each report
at its original preparation date, not a cumulative physical status:

- **R6U1 was not compiled, not GLSL/SPIR-V validated, not run and not benchmarked** in the environment that prepared
  it. Its own logs (`docs/validation-r6u1/`) record PASS for the independent C SIMD check, the R2–R5 Python
  geometry/model checks, three upstream KLD tests, syntax checks, the mixed-KV budget smoke and the first nine R6
  controller tests, and **NOT_RUN_TO_COMPLETION** for the tenth (child timeout/failure). The Rust build, the new
  shader build, GPU parity and any tok/s were BLOCKED there.
- **R6 (the tree before this merge) was compiled on the console** with `tools/ps5/build.sh`, shader variants included,
  in 3m11s. That is compilation only.
- **R1 was compiled and measured** on the console; those are the numbers in the table. **R2–R6 were never
  benchmarked**, and neither were R6U1, R7–R9 or R11U1–R12; none of them inherits the R1 figures as a measurement of its
  own.
- **R7–R9 were prepared without a toolchain and without a console**, as their own documents state: the Rust build, the
  new shader build, GPU parity and any tok/s are pending for all five deltas. What they do ship is evidence from their
  authors' environment — `docs/validation-r8/` copies the R6/R7 campaign tables (four-arm parity, dense64 retries,
  revision comparison) and `docs/validation-venus-v2/` an independent BF16/F16 run on an EPYC host with real
  Qwen3-0.6B weights (maximum causal logit drift 3.3e-5, identical top-1 and identical six greedy tokens). None of it
  was produced on this console, and R9's own document says outright that R9 has no physical parity and that R8's
  physical results are not R9 results.

- **R10–R12 were prepared the same way**, without a Rust compiler, a shader validator or a console, and what ran in
  their environments is Python and C: `check-r10.py`, `check-r11.py` (routed tile coverage), `check-r11u1-audit.py`,
  `check-r12.py` (2322 routed integer geometries), `check-r12-audit.py` (20 000 deduplication scenarios and 16 rejected
  KLD fixtures) and `compare-r12-boundaries.py`, with their logs in `docs/validation-r12/` and
  `docs/validation-r12-audit/`. None of that exercises Vulkan, the `--gpu` arms of `test-r11u1-audit.sh` and
  `test-r12-audit.sh` are `#[ignore]` and have never been run, and the physical R11 campaign R12 cites is R11's
  evidence, not R12's.
- **R13 and its three follow-ups were prepared the same way**, without a Rust compiler, a shader validator or a
  console; what ran is Python and C, off the console: `check-r13.py` (8 cases, 12 arm combinations and a single-marker corruption sweep
  (108 in the archived log, 204 with the current fixtures), 65 792 grid indices and 65 536 IQ4 packed lookups), `check-r13-audit.py` (7 gate tests plus 7 mocked
  campaign cases, 756 rejected dispatch mutations), `check-r13-launch.py` (8 cases, including a mocked tile-only
  campaign and a real process timeout) and `check-r13-final.py` (6 cases over source order and a mock physical gate).
  The logs keep what did **not** run to completion too: `docs/validation-r13/` records the inherited offline suite being
  cut by a tool timeout during the final R11 geometry and the remaining cases being rerun individually,
  `docs/validation-r13-audit/` keeps a `PARTIAL` mock log, and `docs/validation-r13-launch/` an interrupted mock
  campaign that is not counted. The shader compile, the LDS budget test, the 9 072 routed parity cases, both graph
  regressions and the batch quarantine all need the console, and nothing here compiled a single line of Rust or
  created a Vulkan pipeline.
- **R14 and its audits were prepared without a console**, and the R14 documents say so. R14, R14-Audit and R14-Launch2
  ran Python and C only: `check-r14.py` at 11 cases at R14, 18 at R14-Audit, 20 at R14-Launch and 23 at R14-Launch2,
  14 648 dense geometry checks and 936 rejected marker mutations, over a fixed/natural/quality mock, a full raw-dump
  validator and the performance/profiling gates, with logs in `docs/validation-r14/`, `docs/validation-r14-audit/` and
  `docs/validation-r14-launch2/`. R14-Launch is the first round in this series whose own environment had a real
  toolchain: its logs record **248 Rust tests passed and 8 ignored**, **90 SPIR-V modules validated**, 104 inherited
  Python cases and 20 R14 Python cases — with thin LTO, opt-level 1 and **no Vulkan device**. R14-Launch2 added one
  Rust test and three Python cases on top (249 passed / 10 ignored, 127 Python) and kept the `f16tz` boundary
  reproduction as a CPU reference, not a GPU conversion measurement. None of it is console evidence: the 498-geometry
  dense parity arms, the two-slot KV growth test, the context-limit test and the whole campaign in
  [PS5-R14.md](PS5-R14.md) run only there.
- **R14U1 was checked, not run**: `cargo check --offline --locked --release --features ps5-r2 --tests` passed, and 290
  Rust tests (7 ignored) plus 23 Python cases passed with LTO disabled and opt-level 1, including the `/props`
  wrong-key rejection. Several inherited tests return early without a GPU, models or the CUDA toolkit, so this is not
  physical execution, and the delta makes no performance claim.
- **R15 to R15-Final were prepared the same way**, without a Vulkan device: offline Rust 1.100.0 `cargo check` and
  Python only — `check-r15.py` at 15 cases plus the mock orchestrator and evidence tests, with the R14 suite alongside,
  and logs in `docs/validation-r15/`, `docs/validation-r15-audit/`, `docs/validation-r15-launch/` and
  `docs/validation-r15-final/`. The logs keep the failures too: an inherited-copy setup failure and a `cargo check`
  rebuild timeout at R15-Audit and R15-Launch respectively, and the 295 Rust / 140 Python tests quoted at R15-Launch are
  historical, not rerun at R15-Final. The physical mission in
  [PS5-R15-FINAL-AGENT.md](PS5-R15-FINAL-AGENT.md) — capacity probes per pool cap, allocation parity, FULL/MAILBOX/PARTIAL
  at 8K and 64K, GPU/CPU visibility, quality and performance — has not run, and a skipped `#[ignore]` test is not a PASS.

What is still open is written down rather than implied: the A/B/B/A plan, the acceptance criteria, the mixed-KV
quality question and the unresolved `attn_merge` / TurboQuant / MoE shared-flag risks are in
[PS5-R6U1.md](PS5-R6U1.md); the physical build of R7 and R7's dense64 gate are in
[PS5-R7.md](PS5-R7.md); the Rust/parity gates of the Venus kernels are in
[PS5-R7-VENUS.md](PS5-R7-VENUS.md) and [PS5-R7-V2.md](PS5-R7-V2.md); the R4 hybrid failure and the
four-arm race are in [PS5-R8.md](PS5-R8.md), and the replay in [PS5-R9.md](PS5-R9.md). The later
deltas keep the same discipline: R10's route tape and boundary controls are in [PS5-R10.md](PS5-R10.md),
R11's IQ work and its refusal to promote the register-pressure screens in [PS5-R11.md](PS5-R11.md), the
deferred multi-device batching in [PS5-R11U1.md](PS5-R11U1.md) and
[PS5-R11U1-AUDIT.md](PS5-R11U1-AUDIT.md), R12's ordered physical acceptance plan in
[PS5-R12.md](PS5-R12.md), R12-Audit's "do not relax bitwise tolerances to pass" in
[PS5-R12-AUDIT.md](PS5-R12-AUDIT.md), R13's order (build and defensive regression, tiles first, then LUT
modes, then the combination, then quality and long contexts) in [PS5-R13.md](PS5-R13.md), the audit's
measure-the-allocation-cost warning in [PS5-R13-AUDIT.md](PS5-R13-AUDIT.md), and the launch/final gates and
the "no R14 until results are received" freeze in [PS5-R13-LAUNCH.md](PS5-R13-LAUNCH.md) and
[PS5-R13-LAUNCH2.md](PS5-R13-LAUNCH2.md). R14 keeps the same discipline: the dense selection gates and the "do not
claim speedup or promotion before physical evidence" line are in [PS5-R14.md](PS5-R14.md), the hardened evidence
contract in [PS5-R14-AUDIT.md](PS5-R14-AUDIT.md) and [PS5-R14-LAUNCH.md](PS5-R14-LAUNCH.md), the retirement and
rejection rules in [PS5-R14-LAUNCH2.md](PS5-R14-LAUNCH2.md), and what upstream was and was not taken in
[PS5-R14U1.md](PS5-R14U1.md). R15 is no different: the residency hypothesis is in [PS5-R15.md](PS5-R15.md), the contract
that makes it testable in [PS5-R15-AUDIT.md](PS5-R15-AUDIT.md) and [PS5-R15-LAUNCH.md](PS5-R15-LAUNCH.md), the physical
mission with its BLOCKED-not-PASS rule in [PS5-R15-FINAL-AGENT.md](PS5-R15-FINAL-AGENT.md) and the launch freeze in
[PS5-R15-FINAL.md](PS5-R15-FINAL.md). Those documents, not this page, are the acceptance criteria. The
historical fork report is preserved verbatim in
[archive/PS5-fork-612c3c9-README.md](archive/PS5-fork-612c3c9-README.md), with its R1 measurements, and its
own report in `docs/archive/PS5-fork-612c3c9-R1-report.md`.

## Keeping this current

A new round adds a row to the version table, its branch or tag row, its line in the per-version documentation list and
a bullet under validation status — and nothing in the README changes. Keep the per-version document as the authority
and this page as the index.
