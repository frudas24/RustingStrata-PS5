# RustingStrata — PS5 fork

**Experimental fork of [RustingStrata](https://github.com/RustingStudio/RustingStrata) for the PlayStation 5 under
Linux.** Original author Vasyl Trefilov, same [LICENSE.md](LICENSE.md), no endorsement implied. The upstream text,
docs and numbers further down are unchanged and still describe upstream; this fork keeps an opt-in PS5 path on top of
them.

Current tip: **R14-Launch2** (`a4e95a3`) — R14, R14-Audit, R14-Launch and R14-Launch2, documented in
[docs/PS5-R14.md](docs/PS5-R14.md), [docs/PS5-R14-AUDIT.md](docs/PS5-R14-AUDIT.md),
[docs/PS5-R14-LAUNCH.md](docs/PS5-R14-LAUNCH.md) and [docs/PS5-R14-LAUNCH2.md](docs/PS5-R14-LAUNCH2.md). The
round-by-round history from R1 to R13-Launch2 — what each round adds, its switches, its tag, its own document and what
was and was not measured — is in [docs/PS5-VERSIONS.md](docs/PS5-VERSIONS.md), so a new round extends that document
instead of this front page. **No new physical performance is claimed here**: the measured table below is still R1's, and
the 8K/32K/64K IQ32 figures quoted further down are physical **R11**. R4 stays quarantined, multi-device batching and
upstream's relaxed MoE test tolerances stay deferred.

## This fork is meant for the PS5

One purpose: running the engine on a console under Linux — Zen 2 x86-64 with AVX2/FMA/F16C, AMD GFX1013 through the
RADV Vulkan driver, and **one pool of shared GDDR6** instead of separate RAM and VRAM. Nothing here targets a desktop:
the desktop paths are upstream's, and the PS5 behaviour is opt-in (`STRATA_PS5`), so a build without it behaves as
upstream.

What the fork adds, all of it in `main`:

- **`STRATA_PS5` Vulkan profile** (`src/vulkan/mod.rs`): the device is treated as sharing memory, with separate
  local-device and GTT (host-visible) heap budgets, a per-allocation budget check, and a reserve borrowed from Linux
  `MemAvailable` (`src/memory.rs`, `STRATA_PS5_HOST_RESERVE_MB`), so expert pools are sized from what the console
  actually has instead of from a desktop's assumptions.
- **Direct uploads** (`src/vulkan/mod.rs`, `src/backend.rs`): fresh uploads above 64 KiB go straight into
  `HOST_VISIBLE` + `HOST_COHERENT` device-local memory, without a staging copy and without a pre-clear, and F16 weights
  stream to F32 through a bounded 4 MiB scratch buffer (`upload_bytes`) instead of a whole-tensor F32 host allocation.
- **CPU side** (`src/cpu_moe.rs`): Q8_K block sums fused into the existing AVX2 packing, and per-batch deduplication of
  activation quantization; upstream's own CPU changes from 1.4.0 are kept next to them. These apply to every build,
  not only to the PS5 one.
- **PS5 rounds R2 to R13**, each behind its own default-off switch and with its own document: what each round adds, its
  opt-in switches and its tag are in [docs/PS5-VERSIONS.md](docs/PS5-VERSIONS.md). None of them promotes anything —
  R4's hybrid scheduler and the file-backed import stay quarantined behind an explicit research switch, and every number
  they report comes from their authors' environment, not from this console.
- **Tooling** (`tools/ps5/`): `build.sh` (explicit `znver2`, fat LTO, one codegen unit, target-feature check),
  `env.sh`, the `run.sh` preset, `diagnose.sh`, `test.sh`, `test-merge.sh`, `test-r2.sh`–`test-r7.sh`, `bench.sh`,
  `bench-r2.sh`–`bench-r5.sh`, `check-r2.py`–`check-r6.py`, `summarize*.py`, `kv-budget.py`, `parity-r4.py`,
  `pgo-r6.sh`, `autotune-r6.py` and `probe-r6.sh`, plus the later gates: `test-r7-gemm.sh`, `check-r7-gemm.py` and
  `bench-r7-gemm.py` (dense64 fingerprint and A/B); `test-venus.sh` with `check-venus-cpu.py`,
  `check-venus-trace.py`, `venus-f16-check.c`, `venus-real-model.py` and `venus-real-weights.c` (F16/BF16 parity);
  `test-r8-contract.sh` with `r8-run-guarded.py`, `check-r8.py` and `compare-r8.py` (four-arm contract campaign); and
  `test-r9.sh` with `check-r9.py` and `compare-r9.py` (single-expert replay); and the R10–R13 gates: `test-r10.sh`
  with `check-r10.py`, `compare-r10.py` and `compare-r12-boundaries.py`, `test-r11-iq.sh`, `test-r11u1.sh`,
  `test-r11u1-audit.sh` with `verify-r11u1-batch.py`, `check-r11.py`, `check-r11u1-audit.py`, `test-r12-iq.sh`,
  `test-r12-audit.sh`, `check-r12.py`, `check-r12-audit.py`, `bench-r11.py` and `quality-r11.py`, plus `test-r13-lut.sh`
  (isolated full-buffer parity per LUT arm), `test-r13-audit.sh` (offline/cpu/gpu chain), `test-r13-final-graph.sh`
  (the two graph regressions with one success marker each), `check-r13.py`, `check-r13-audit.py`, `check-r13-launch.py`,
  `check-r13-final.py` and `r13-campaign.py` (A/B/B/A arms with pooled and per-shape gates, quality and profiling).
  None of it modifies the console or the system.

### Measured on one console (R1, historical)

PS5 under Linux 7.3.3 with `amdgpu.gttsize=12888` (13.09 GiB combined GTT+VRAM ceiling), `Qwen3.6-35B-A3B-UD-Q2_K_XL`
Vulkan, `--ctx 8192 --chunk 512 --kv q8 --threads 6 --vram-margin 2048 --ram-margin 1536 --cache-ram 256 --mtp 0`,
`STRATA_FIXED_EXPERTS=1`, 3 repetitions, one session, serial:

| run | pp512 prefill / decode tok/s | pp4096 prefill / decode | experts resident |
|---|---:|---:|---:|
| this fork, PS5 profile on (`STRATA_PS5=1`) | **294.5 / 86.8** | **347.0 / 83.5** | **9703/10240** (94.2% hit) |
| same binary, profile off (`STRATA_PS5=0`) | 144.9 / 33.2 | 300.1 / 41.5 | 5344/10240 (51.4%) |
| 1.3.7 + prefill-protect only (`b7b832b`), for reference | 185.7 / 41.1 | 278.0 / 42.0 | — |

That run reported `PS5 fresh weights: mapped 1 401 266 176 bytes, staged 1 034 752 bytes` (0.07% still through the
staging path) and `worker busy` falling from 13 706 to 1 833 µs/token. It is one session in one order with 3 samples
per cell, so order and thermals can bias small deltas; the method and its limits are in [docs/PS5.md](docs/PS5.md).

The model behind every number here is the GGUF `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf` (~11.7 GiB) with the optional MTP
head `mtp-Qwen3.6-35B-A3B-Q8_0.gguf`. A BF16 (~70 GB) or FP8 (~35 GB) checkpoint neither fits the 13.09 GiB ceiling
nor is a format this engine loads, which reads GGUF.

**Those three rows belong to R1 and to the pre-merge prefill-protect build.** Later evidence lives in the documents,
not in this table: [docs/PS5-R7.md](docs/PS5-R7.md) summarizes the supplied physical R6 campaign (one exploratory run per
depth, 65024 prompt tokens at 139.5 prefill / 53.0 decode) and [docs/PS5-R8.md](docs/PS5-R8.md) a single-run R7
comparison whose own text says the 8K decode delta comes from a slow baseline arm and is not a causal gain. No R6U1,
R7, R8, R9, R10, R11U1, R12 or R13 benchmark of this tree is claimed here. Building a tree is not a measurement, and the
per-version documents state themselves that their authors had no console, no toolchain and no weights when they were
written. Treat R2–R13 as candidates until a benchmark says otherwise.

The one body of console evidence added after R1 is the physical **R11** campaign archived in
[docs/validation-r12/](docs/validation-r12/physical-r11-results.md): routed IQ32 against the same binary's baseline at
three contexts, 8128, 32256 and 65024 prompt tokens, gave prefill 314.4→408.0, 206.2→242.7 and 139.8→155.6 tok/s with
decode 97.7→101.0, 82.4→84.1 and 67.4→67.3. Those are R11 numbers on the author's console with a specific build and
residency (all 10240 experts resident, 100% hits at the near-64K run), the A/B/B/A prompt arms are 8K-only, and the
corpus is synthetic and repeated; they are not a claim about R12, not raw-logit equivalence, and not general
intelligence equivalence.

### Build and run on the console

No sudo, and nothing installed outside the source tree:

```sh
bash tools/ps5/diagnose.sh        # what the console gives the engine (GTT, VRAM, kernel, weights)
bash tools/ps5/build.sh           # needs cargo/rustc; glslc + spirv-val for the R2 shader variants
bash tools/ps5/test-merge.sh      # compile every test target, CPU-only gate
bash tools/ps5/test.sh --gpu      # Vulkan tests on the console
bash tools/ps5/test-r2.sh         # per-version gates; R5 also runs symmetric and mixed K/V pairs
bash tools/ps5/test-r5.sh
bash tools/ps5/test-r7.sh         # R7: empty attention and MoE mailbox gates
bash tools/ps5/test-r7-gemm.sh    # R7: dense128/dense64 fingerprint comparison
bash tools/ps5/test-venus.sh --cpu   # R7-V1/V2 CPU kernels; no GPU and no shader compiler needed
bash tools/ps5/test-r10.sh        # R10 frozen-route replay; PS5_R12_BOUNDARY_TRACE=1 adds the R12 boundaries
bash tools/ps5/test-r11-iq.sh     # R11 IQ CPU contracts and the routed IQ32 GPU fingerprint
bash tools/ps5/test-r11u1-audit.sh --offline  # defensive audit; --cpu and --gpu need a toolchain and the console
bash tools/ps5/test-r12-iq.sh     # R12 routed integer tiles: 1296 geometries per arm at 0/32/64
bash tools/ps5/test-r12-audit.sh --offline    # R12 audit gate; --gpu needs the console
bash tools/ps5/test-r13-audit.sh --offline    # R13 chain: the four R13 checkers, R12 audit, check-r6; --cpu/--gpu need a console
bash tools/ps5/test-r13-audit.sh --gpu results/r13-launch2-parity   # graph regressions first, then 9072 routed parity cases
bash tools/ps5/run.sh chat  --model "$MODEL" --ctx 8192 --k q8 --v q4   # mixed KV (R6U1)
bash tools/ps5/run.sh serve --model "$MODEL" --ctx 65536 --kv q8
```

`build.sh` sources `env.sh`, so the build always gets `-C target-cpu=znver2`, fat LTO, one codegen unit and a
`PS5_TARGET` of `x86_64-unknown-linux-gnu`; it verifies that avx2/fma/f16c really are in the target before compiling.
The `ps5-r2` Cargo feature (five extra shader variants built with `glslc` and checked with `spirv-val`) is on by
default in that script; `PS5_R2_BUILD=0` falls back to the R1 shaders on a console without the shader tools.
`PS5_R5_ALL_PAIRS=1` widens the R5 test from 8 to 16 K/V pairs. R7's repaired shaders need a recent shader
toolchain: the campaign used Shaderc 2026.4 and SPIRV-Tools 2025.1, and glslc 2023.8 fails the packed-dot compile.
The R8, R9, R10, R11, R12 and R13 research campaigns are run separately, with the MoE model and a directory that must not
exist yet: `bash tools/ps5/test-r8-contract.sh "$MODEL_MOE" results/r8-contract`,
`bash tools/ps5/test-r9.sh "$MODEL_MOE" results/r9-layer0`,
`bash tools/ps5/test-r10.sh "$MODEL_MOE" results/r12-causal` with `PS5_R12_BOUNDARY_TRACE=1`, and
`bash tools/ps5/test-r13-lut.sh results/r13-lut-parity` for the LUT arms. The R12 benchmark arm is compared against
IQ32, not against an old baseline, and refuses to run without its marker in both arms:

```sh
for c in iqint32 iqint64; do
  python3 tools/ps5/bench-r11.py --model "$MODEL_MOE" --candidate "$c" --out "results/r12-$c-8k" \
    --ctx 8192 --pp 128,512,2048,4096 --tg 32 --reps 3 --min-ram-mb 1024
  python3 tools/ps5/quality-r11.py --model "$MODEL_MOE" --candidate "$c" --corpus "$CORPUS" --out "results/r12-$c-quality"
done
```

No R12 promotion is possible on aggregate alone: [docs/PS5-R12.md](docs/PS5-R12.md) requires a 3% aggregate gain, no
phase below −5%, the signature and dispatch gates, and an independent quality corpus.

R13 runs through `r13-campaign.py`, which holds the R12 tile fixed across the arms, keeps holdout and corpus identity,
and rejects a no-op scored comparison; the LUT parity gate keeps its own script. The order is the one its document
fixes: select the R12 tile first, isolate each LUT mode against it, then the combination, and finally compare the
winner against R11 IQ32 on the same binary and machine state.

```sh
for lut in iq2 int all; do
  python3 tools/ps5/r13-campaign.py run --model "$MODEL_MOE" --tile "$TILE" --lut "$lut" \
    --out "results/r13-t${TILE}-${lut}" --ctx 8192
done
python3 tools/ps5/r13-campaign.py run --model "$MODEL_MOE" --tile "$TILE" --lut "$LUT" --profile-only --out results/r13-profile
python3 tools/ps5/r13-campaign.py run --model "$MODEL_MOE" --tile "$TILE" --lut "$LUT" --corpus "$QUALITY_CORPUS" \
  --out results/r13-quality --ctx-len 512 --chunks 8
```

If R12 wins and every LUT loses, the last comparison is `--lut off --base-tile 0 --tile "$TILE"`; if both lose, R11
IQ32 stays rather than forcing a candidate. Acceptance is pooled **and** per-pair ≥3%, no phase below −5%, ≤15% drift,
identical holdout/corpus and no promotion from a profile-only run — the gates in [docs/PS5-R13.md](docs/PS5-R13.md) and
[docs/PS5-R13-AUDIT.md](docs/PS5-R13-AUDIT.md), not this README.

### Rollback

One variable at a time, no rebuild:

```sh
STRATA_PS5=0                     # the whole Vulkan profile; the CPU and F16 changes stay
STRATA_PS5_GTT=0                 # only the GTT budget split
STRATA_PS5_DIRECT=0              # only the direct upload path
STRATA_PREFILL_PROTECT=1|strict  # opt back into the fork's old prompt handling (now OFF by default, see R6U1)
```

Every switch added after R1 is off by default, so a plain build is R1 behaviour plus upstream; the exact value each one
accepts, the research-only tracers that must not be left on for a timed run, and the tag that rebuilds every earlier
point (`git switch --detach ps5-r3`, `bash tools/ps5/build.sh`, measure) are in
[docs/PS5-VERSIONS.md](docs/PS5-VERSIONS.md).

### R6U1: what the upstream merge changed

R6U1 is a three-way **content** merge of upstream `260a11c9` (1.4.0) onto the fork `612c3c9`, not another round of
hardware optimisation: 171 files changed, no source file removed, and the seven conflicts (`expert_cache`,
`gpu_model`, `lib`, `main`, `vulkan/mod`, `gemmi.glsl`, `tests/backend`) resolved in source. What it changes in
behaviour:

- **`STRATA_PREFILL_PROTECT` now defaults to OFF** (upstream policy; the fork had it on). Upstream reports that with
  protection on, the reply's expert hit rate on Qwen3.6-35B-A3B fell from 83% to 76% on an 8k prompt with a 128-token
  reply. `1` and the stricter `strict` remain available, R6's autotuner pins `0`, and the next-layer read-ahead and
  cold-expert release stay on regardless. The binary measured in the R1 table above was the pre-merge, protection-on
  one: reproduce it with `STRATA_PREFILL_PROTECT=1`.
- **Independent K/V formats adopted**: `--k`/`--v` override each half of `--kv`, with Vulkan specialization IDs 15/16
  and R5's pair loads harmonised. R6's calibration profile is still symmetric and now rejects a stale binary
  identity, so old profiles must be recalibrated rather than reused.
- **Two experiments are refused on the PS5 rather than mis-run**: TurboQuant Vulkan
  (`src/vulkan/mod.rs`, "PS5: TurboQuant Vulkan is not validated") and `STRATA_KV_HOST`, which is a CUDA
  host-attention experiment. Upstream's code for both is kept byte-for-byte; keeping it is not a claim that it works
  on the console.
- **Upstream's new architectures are adopted as upstream** (Raon and the Inkling 2, Gemma, DeepSeek and GLM changes,
  plus tokenizer, grammar, vision and serving work). Carrying them is not evidence that they run on the PS5.

### PS5 version history

The per-round record this README used to carry — the branch and tag table, the R1–R13 version table with each round's
opt-in switches, the per-version document list, the exact switch semantics, and what was and was not measured in every
round — is in [docs/PS5-VERSIONS.md](docs/PS5-VERSIONS.md). It lives there so that a new round extends one document
instead of this front page. The per-version documents, not this README, are the acceptance criteria: each one states its
own contracts, its switches and its limits.

The licence and the credit are unchanged: original RustingStrata by Vasyl Trefilov, distributed under the same
[LICENSE.md](LICENSE.md), no endorsement implied. **Upstream's own README follows (version updated to 1.4.1).**

---

# RustingStrata

[![Reviewed by Aletheore](https://img.shields.io/badge/Reviewed%20by-Aletheore-16140F)](https://aletheore.com)

A pure-Rust inference engine for GGUF models, built for MoE models that do not fit in VRAM. The CUDA kernels are
compiled at run time with NVRTC, and the same kernels run on Vulkan: no C++ build step, no ggml. Experts that do not
fit in VRAM run on the CPU at the same time as the GPU work, and the expert placement adapts to the routing it sees.

Supported models: Qwen3, Qwen3-Next, Qwen3.5/3.6, Qwen3.8-Flash-Next, Recursive Flint, Gemma 4, DeepSeek-V4.1-Flash,
GLM-5.3-Flash, Hy4-flash, Inkling 2 Mini and Kolibri 1.1. The architectures, the GGUF types and the notes for each model are in
[docs/MODELS.md](docs/MODELS.md).

Version 1.4.1.

## Numbers

Qwen3.6-35B-A3B on an RTX 3060 12 GB (Ryzen 5 7600X, 32 GB RAM), CUDA, greedy, against llama.cpp tuned for the same
file. Neither file fits in VRAM.

| | RustingStrata | llama.cpp |
|---|---|---|
| UD-Q5_K_M (25.2 GiB), decode after a 4K prompt | **80.5 tok/s** | 64.4 |
| UD-Q5_K_M, prefill of a 4K prompt | **1530 tok/s** | 1118-1122 |
| UD-Q2_K_XL (11.7 GiB), decode after a 4K prompt | **113.4 tok/s** | 66.5 |
| UD-Q2_K_XL, prefill of a 4K prompt | 2216 tok/s | ~2236 |

### Many users at once

`serve --parallel N` decodes the requests together in one batched forward (CUDA). Same machine, same load script
(`tools/loadtest.py`: N streamed chats at once, 128 reply tokens each, greedy), total decode tok/s:

| Clients | Qwen3-4B, RustingStrata (Q4_K_M) | Qwen3-4B, vLLM 0.33 (bf16) | Qwen3.6-35B-A3B UD-Q5_K_M, RustingStrata |
|---:|---:|---:|---:|
| 1 | 91.3 | 36.7 | 49.0 |
| 4 | 228.1 | 139.9 | 88.9 |
| 16 | 799.0 | 520.1 | 100.7 |
| 64 | 1698 | 1688-1765 | 129.3 |

vLLM runs bf16 weights and RustingStrata Q4_K_M, so the dense columns are not like for like. The 27 GB MoE file does
not fit on the 12 GB card, so vLLM was not run on it. RustingStrata reads each expert once for all requests of a step,
runs the experts that are not in VRAM on the CPU, and keeps slot state that does not fit in VRAM in RAM. The MoE
column moves by about 30% between runs on this machine (the 27 GB file is read through a 30 GB page cache).

The method, the ranges, Vulkan, the other models and the quality checks are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

Windows (PowerShell; installs to `%LOCALAPPDATA%\Programs\RustingStrata`, adds it to PATH and makes a Start menu
entry that opens the chat page):

```powershell
irm https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.ps1 | iex
```

Linux x86_64 (installs to `~/.local/bin`):

```sh
curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh
```

Arch Linux: `yay -S rustingstrata-bin` (AUR). Or download a binary from the
[releases page](https://github.com/RustingStudio/RustingStrata/releases), or build it (Rust 2024 edition; on Windows
install the Visual Studio C++ Build Tools first):

```sh
cargo build --release    # the binary is target/release/rustingstrata
```

Then `rustingstrata serve --gpu --open` opens the chat page, which downloads models, and `rustingstrata interface`
asks a few questions in the terminal. `rustingstrata update` replaces the binary with the newest release (`--check`
only says whether one is out); `serve` prints a line at start when a newer release is out. A binary installed by a
package manager (the AUR package) is updated with that package manager.

A GPU run needs one of:

- an NVIDIA driver with the CUDA NVRTC library (loaded at run time). Volta (sm_70), Turing (sm_75) and Ampere or newer
  (sm_80+) work; CUDA 13 dropped Volta, so a V100 needs the 12.x toolkit. Pascal and older use Vulkan.
  The library is found by name (`libnvrtc.so`; on Windows `nvrtc64_130_0.dll` or `nvrtc64_120_0.dll`, on `PATH` or
  under `%CUDA_PATH%\bin`); `STRATA_NVRTC` names another file. Without it the run falls back to Vulkan.
- a Vulkan 1.3 driver with shaderFloat64, int8/16/64 and subgroup size 32 or a fixed 64 (tested on RTX 3060, Radeon VII
  and V100; Intel Arc lacks shaderFloat64).
- for `--backend hip`: a ROCm runtime with hiprtc (`libamdhip64.so`, `libhiprtc.so`), also loaded at run time; the
  kernels are compiled for the card's `gfx` target on first use. Experimental — status, numbers and limits are in
  [docs/HIP.md](docs/HIP.md).

`--gpu` picks CUDA when it loads, else Vulkan; `--backend` chooses (`cuda`, `vulkan` or `hip`). The first CUDA run compiles the kernels (~15 s) and
caches them. Every GPU tried so far is in [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md).

## Quick start

Run `rustingstrata` with no arguments (double-click `rustingstrata.exe` on Windows). It starts a server on
http://127.0.0.1:8080 and opens a chat page that downloads models from Hugging Face and switches between the ones in
your models folder. Any app that takes an OpenAI-compatible address (Open WebUI, Jan, SillyTavern, code editors) can
use `http://127.0.0.1:8080/v1`.

`rustingstrata interface` asks for the model, the mode (terminal chat, chat page, API server, speed test), GPU or CPU,
the context length and the address, prints the command these make and runs it.

With flags:

```sh
M=path/to/model.gguf

rustingstrata calibrate --model $M --dry-run  # preview the workload matrix and knob space
rustingstrata calibrate --model $M     # once per model and machine: best chunk, MTP drafts, short threshold
rustingstrata chat --model $M --gpu    # --think for thinking mode, --temp 0.7 to sample
rustingstrata generate --model $M --gpu --prompt "Write a haiku about rivers." -n 128
rustingstrata serve --model $M --gpu --addr 127.0.0.1:8080
rustingstrata bench --model $M --gpu --pp 512,4096 --tg 128
```

Without `--gpu` the model runs on the CPU reference, which is slow and meant for checking. DeepSeek, GLM, Hy4 and
Inkling 2 open the GPU by themselves.

## Docs

- [USAGE.md](docs/USAGE.md): flags, the chat page and MCP tools, the OpenAI and Anthropic APIs, prompt caching,
  several GPUs.
- [CALIBRATION.md](docs/CALIBRATION.md): the budgeted search, task corpora, the `spec` sweep and the JSON file.
- [MODELS.md](docs/MODELS.md): supported architectures and GGUF types, notes and caveats for each model.
- [BENCHMARKS.md](docs/BENCHMARKS.md): every model against llama.cpp; older runs are in the
  [benchmark history](docs/README.md#benchmark-history).
- [HOSTING.md](docs/HOSTING.md): running a server for other people.
- [SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md) and [AMD.md](docs/AMD.md): the GPUs tried so far and AMD notes.
- [VISION.md](docs/VISION.md): image input. [LORA.md](docs/LORA.md): LoRA adapters.
- [PS5-VERSIONS.md](docs/PS5-VERSIONS.md): this fork's PS5 port round by round — what each version adds, its switches,
  its tag and what was measured — with one document per version in `docs/` ([PS5.md](docs/PS5.md) for R1,
  `PS5-R2.md` … `PS5-R13-LAUNCH2.md`) for its contracts, switches and limits.
- [ROADMAP.md](ROADMAP.md): what is planned next, by section; ideas from users are welcome.

## Development

```sh
cargo test --release                      # GPU tests need the model: STRATA_MODEL=path/to/model.gguf
python -I tools/parity.py $M --extra "--gpu" --tag gpu   # agreement with llama.cpp (needs llama-server once)
```

CI only builds, so run the tests before a pull request.

Source map: `src/gguf.rs` (file reader), `src/quant/` (dequantization), `src/model.rs` (CPU reference forward),
`src/cuda/` and `src/vulkan/` (GPU kernels, behind `src/backend.rs`), `src/gpu_model.rs` (GPU forward),
`src/expert_cache.rs` (expert placement), `src/deepseek/`, `src/glm/`, `src/hy4/`, `src/inkling2/` and `src/gemma4/`
(the models with their own forward), `src/serve.rs` (HTTP), `src/chat.rs` (chat templates and tool calls),
`src/main.rs` (CLI).

## License

RustingStrata is released under the [RustingStrata License 1.0](LICENSE.md). You may use, modify and distribute it,
including for commercial services, as long as you keep the license and credit Vasyl Trefilov as the original author.
You may not sell RustingStrata itself.
