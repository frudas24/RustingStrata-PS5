# PS5 R15-Audit — defensively checked residency contract

Base: `560df3288c813a2fecfac6a947b2db24a90f8a41`. Read `PS5-R15.md` for the physical mission; this delta supersedes its evidence contract, not its hypotheses. No shaders, CPU expert arithmetic, attention, quantization, or adaptive allocator introduced.

## Corrections

- Strict regimes require real Vulkan heap-budget support, one GPU/slot, no MTP or ngram speculation, MoE and no R4 prefill. Reject unsupported options before the loader can silently adjust them. Pool cap without a regime is invalid. Legacy allocation remains unchanged in intent.
- Pool arithmetic: checked slot size, count/byte bounds, exact integer proportional capacity, reject all-zero placement. A single pool may have zero logical slots; the backend can still allocate its minimum buffer size. Validate ownership and slot table in both directions before device table readback.
- Preserve real driver errors: typed heap-budget rejection, distinguish from generic Vulkan errors; strict mode retains allocation errors across candidate heaps and stops on device loss. Successful alternative candidates remain allowed. A failed budget probe is not itself an allocation failure.
- Reconstruct whole-layer first-fit pool geometry in Python; validate cap, partial budget, full bytes, capacities, occupancy, and topology separately from placement. Logical bytes are not physical Vulkan allocation size. This is not an assertion that physical heaps or addresses match.
- Count CPU expert/token pairs after worker computation before publishing DONE; match routed misses, reject CPU prefill, preserve worker resumes for diagnosis. These counters do not prove that every output was consumed correctly or establish the numerical cause of divergence.
- Validate evidence and input identity around comparisons. A timeout or RAM guard cannot be classified as a capacity failure simply because a shortfall marker appeared earlier. Strict R14 bench/quality reference validates requested cap too.
- Expose thread/chunk parameters with the existing campaign allowlist; require pp >= 32 for the batched prefill diagnostic. The cap choices (512/1024/2048 MiB) and the Qwen kernel marker checks are intentional experiment constraints, not a generic MoE autotuner. The 9036 MiB historical partial budget is an example, not a default or a guaranteed resident count.

## Launch

Use the same physical mission and immutable model, driver and corpus as R15. Rebuild and rerun all inherited physical gates before the causal campaign. In particular:

```bash
PS5_R2_BUILD=1 bash tools/ps5/build.sh
python3 tools/ps5/check-r15.py
bash tools/ps5/test-r14-audit.sh --offline
bash tools/ps5/test-r14-audit.sh --cpu
source tools/ps5/env.sh
cargo test --locked --release --target "$PS5_TARGET" --features ps5-r2 --lib expert_cache::tests:: -- --test-threads=1
```

Continue inherited GPU, batch, context and KV growth gates from R15/R14. Capacity probes at allocated 64K with short prompt first, then cross-geometry parity at 8K, then full/mailbox/partial/full; finally strict R12 comparisons at depth. Preserve failures; no silent budget relaxation. Old R15 logs lack the new counters and should not be used as passing evidence for this contract.

New required end marker counters: `cpu_decode_pairs`, `worker_resumes`. FULL and MAILBOX require both zero; PARTIAL requires completed CPU pairs equal routed misses, actual staged prefill and misses. A failure to exercise the intended workload is not numerical evidence. Inspect first divergent FP32 row separately from argmax changes and worker resume counts. Geometry comparison demands exact output identity. A full-only probe is not cross-geometry proof.

## Offline validation and limitations

Rust 1.100.0 offline, znver2, release opt-level 1, LTO disabled. Commit `f5e49c8` passed cargo check all test targets and 294 actual Rust tests (198 lib, 51 binary, 11 GGUF, 1 R14 dense, 33 serving; 7 ignored). Commit `9d31950` subsequently strengthened the multi-candidate error precedence and passed cargo check all test targets and the same five Rust suites again (294 passed, 7 ignored, zero failures). Repeated tests are not counted twice. 138/138 Python tests passed from a Git clone (11 R15, 23 R14, 101 R6–R13, 3 KLD), including strict R14 bench/quality mocks and adversarial plan/counter controls. Initial R14 and R13 mock runs from a source-only copy failed because git metadata was absent, not because a shader failed. Logs preserve that distinction. See `validation-r15-audit/` for actual completed runs. No Vulkan device in this environment; no new physical evidence, no assurance of all driver error recovery, no numerical fix for partial residency. Endpoints of table readback do not prove every intermediate state. No promotion of any cap. Physical fat LTO, full/partial and strict 64K validation pending.
