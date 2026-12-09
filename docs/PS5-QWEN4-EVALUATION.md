# Qwen4 evaluation on PS5

This candidate starts at RustingStrata upstream commit
`48313199696d0ed1e5e38a44892afb2880148119` on `main`. The PS5 release
baseline remains the fork's `1b4972293490d6de1fe0918246614e78507a6763`.
The candidate ports the ReopGo handoff checkpoint for the Qwen XML template.
Qwen4 uses its upstream chat template and reasoning controls.

Upstream handles the `qwen4exp` tokenizer, fused hyper-connection weights,
PLE n-gram table, sparse attention and batched multimodal prefill. Use those
paths for evaluation. The fork's older multimodal checkpoint and launcher
flags were written against a different serving implementation.

The upstream Q5_K_M example consists of 39.5 GB over two shards, including a
14.3 GiB n-gram table. That example exceeds the PS5's measured Linux RAM
before accounting for weights, KV or workspace. A smaller expert quantization
does not by itself establish that its accompanying PLE data fits. Inventory
all shards, their tensor types and sizes, and any separate projector or PLE
file before attempting physical execution. The published CUDA/HIP host-KV
route is unavailable on Vulkan.

## Merge resolution

The upstream engine, Cargo manifest, shaders and checked-in SPIR-V were
resolved as a matched set. The PS5-only research documents and evidence are
retained as historical material. The old PS5 build scripts, shaders, physical
tests and launch flags target the first parent; the first parent or the
existing release branch remains the reproducible source for those results.

The engine diff against the upstream parent is limited to the ReopGo Qwen XML
handoff checkpoint and its regression test. The upstream Qwen4 wire template,
vision implementation and Vulkan kernels remain authoritative. This candidate
is for measuring generic Vulkan on PS5. The R-series Vulkan, expert residency
and selective attention patches require a separate port with regression tests.

## Physical validation

1. Build the unmodified candidate on a Linux target, then run the XML handoff
   regression and the upstream tokenizer and GGUF tests.
2. On PS5, record the Vulkan device, heap budgets, available RAM and swap
   before loading a model. Start with one slot, Q8 KV and MTP off.
3. Validate correct template selection and a short text prompt against the
   upstream reference. Record PLE residency, expert placement, RSS, GTT,
   decode misses and disk activity. Stop on device loss or a memory guard.
4. Increase context only after establishing a stable baseline. Measure 64K
   separately before claiming suitability for ReopGo. Run the Qwen4
   GPU/CPU and multimodal tests with the required local assets.
5. Port and retest fork-specific Vulkan and residency changes individually.
   Regenerate affected SPIR-V from the reconciled shaders and check the PS5
   shader contract before merging the production branch.

See [model notes](MODELS.md#qwen4-35b-a3b-ud-q5_k_m-395-gb) and
[upstream serving benchmarks](BENCHMARKS.md#qwen4-35b-a3b-ud-q5_k_m).
