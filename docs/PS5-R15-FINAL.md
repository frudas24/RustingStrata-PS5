# PS5 R15-Final — fourth defensive audit, launch freeze

Exact parent: `d9ca0a0cdc2aaee19264511070fb827701951ca1` (R15-Launch). This delta contains no new kernels, allocator geometry, arithmetic, quantization, attention, or performance policy. The physical mission is in `PS5-R15-FINAL-AGENT.md`; original rationale and previous limitations remain in `PS5-R15.md`, `PS5-R15-AUDIT.md`, and `PS5-R15-LAUNCH.md`.

## Findings

1. **Strict quality repeatability**: reproduced with identical A/B dumps containing +0.0 in one repetition and -0.0 in another. Existing whole-dump equality and greedy checks accepted them. Strict R14 quality now checks per-workload, per-step FP32 row hashes across repetitions while reading the raw bytes. Ordinary R14 retains its original contract. R15 causal retains its existing repeat gate.
2. **Evidence closure**: earlier R14 strict and R15 causal could accept a log or JSON modified after inspection, and R14 did not recheck already inspected FP32 dumps at campaign completion. Bind log/result inspections to SHA-256 and file identity; record the request, checked record, identity and dump, then revalidate all before success. Emit `artifact_sha256` for successful strict/causal campaigns. Strict bench-to-quality additionally requires and rechecks the new benchmark manifest, then runs the existing semantic residency, workload and greedy gates. Old strict benchmark references must be rerun; legacy references unchanged. The manifest is an integrity record, not a signature or immutable storage. Filesystem checks do not prove absence of concurrent mutation between checks. KLD is not promoted; its existing semantic validator is unchanged.
3. **Ambiguous residency evidence**: Python's normal JSON decoder silently accepted duplicate keys, including contradictory nested slot and counter fields. Reject duplicate keys recursively in all three residency records.
4. **Mailbox diagnostic read**: `r15_routing` checked REQ/NTOK but then used the legacy reader, which reread and clamped NTOK. Use the checked token count for the bulk read and recheck REQ/NTOK after a fence. No change to the CPU expert worker, shader, DONE protocol, or legacy route. This is a post-forward detection improvement, not a proof of physical visibility, race freedom, or protection of the worker's earlier read.

## Evidence obtained in this environment

- Verified SHA-256 of the original Launch bundle, exact HEAD and `git bundle verify` before changes.
- Actual R15 Python: 15 passed, including duplicate keys, signed-zero repeat divergence, mutation of an already inspected JSON at final identity, strict quality integration and bench reference corruption. Mock tests are not GPU execution.
- Actual R14 Python: 21 selected passed. Excluded `test_dense_lanes_and_edges` and `test_actual_shell_campaign_and_negative_controls` from this run; execute the full suite on PS5.
- Rust 1.100.0 offline, `znver2`, opt-level 1, LTO disabled, codegen-units 16: first cargo check timed out rebuilding; retry `cargo check --offline --locked --release --features ps5-r2 --tests` completed (exit 0). No new Rust test execution or physical Vulkan results claimed. The 295 Rust and 140 Python tests from Launch are historical, not newly run here. Logs are in `validation-r15-final/`.
- Physical proof remains required: FULL/MAILBOX/PARTIAL, pool allocation and 64K context, GPU/CPU visibility, quality/performance, fat LTO. Do not promote any cap or kernel solely from this audit.
