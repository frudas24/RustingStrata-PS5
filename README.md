# RustingStrata for PS5 Linux

A fork of [RustingStrata](https://github.com/RustingStudio/RustingStrata), Vasyl Trefilov's Rust inference engine for GGUF models, with a Vulkan profile for the PlayStation 5. This fork's serving baseline is **R15-Final** (`4f78592`, engine version 1.4.1) plus the Qwen serving-cache fixes in `99210bf` and `ee03a54`.

The validated configuration serves **Qwen3.6-35B-A3B UD-Q2_K_XL at 65,536 tokens with all 10,240 experts resident** on one PS5. It uses RADV on AMD GFX1013, a six-thread CPU configuration, Q8 KV, a prefill chunk of 512 and a 1,024 MiB expert pool cap. MTP is disabled. The GPU and CPU share physical memory, and the PS5 profile accounts for the driver-reported local and GTT heap budgets separately.

## Physical results on PS5

### Qwen 35B at 8K, 32K and 64K

R15-Final measured these rates on one console, with strict full residency and the same GGUF and binary across the arms. A uses R11 IQ32 with the R12 tile disabled. B adds R12 IQINT64. Each range spans the prose, holdout and corpus workloads at the indicated depth. Decode uses 32 prescribed tokens.

| Context | Prompt tokens | A prefill / decode (tok/s) | B prefill / decode (tok/s) | IQINT64 decision |
|---|---:|---:|---:|---|
| 8K | 7,680 | 391.50–413.45 / 101.40–101.90 | 435.15–451.65 / 99.40–100.95 | PASS on all three workloads |
| 32K | 32,256 | 236.00–242.40 / 83.30–83.85 | 250.45–255.30 / 83.35–83.85 | NO_ROI under the paired acceptance gates |
| 64K | 65,024 | 152.40–155.35 / 67.15–67.60 | 158.50–160.50 / 67.05–67.65 | NO_ROI under the paired acceptance gates |

The quality gates confirmed full FP32 logit identity, cross-validated greedy predictions and identical natural generation at all three depths. The 1,024 MiB cap held full residency in two independent 64K capacity loads and in the deep controls. The 2,048 MiB cap was rejected twice at 64K, and the 512 MiB cap passed one of two attempts. Acceptance requires a 3% gain in the aggregate score and in each paired comparison. The 64K serving preset below uses A.

The physical results come from `R15-Final-Report.7z`, notably its R12 benchmark, quality and natural summaries and its residency logs. The [R15-Final procedure](docs/PS5-R15-FINAL-AGENT.md) specifies the commands and acceptance gates. The older R1 results remain in [the original PS5 measurements](docs/PS5.md), and the separate [R11 IQ32 comparison](docs/validation-r12/physical-r11-results.md) records the improvement against its own control. These runs used different controls and workloads.

### Packed Q8 attention at 64K

The serving preset selects R5 at 1,024 threads. In a separate physical A/B/B/A comparison at 65,024 prompt tokens with all experts resident, it raised prefill from **152.5 to 164.85 tok/s (+8.10%)**, saving about 32 seconds. Fixed decode stayed near 63 tok/s and all four full FP32 output dumps matched byte for byte. [Configuration, per-arm results and hashes](docs/PS5-R5-PACKED-Q8-64K.md).

### Serving and prompt reuse

The Qwen XML template keeps the changing ReopGo conversation handoff outside the stable system and tool block. The backend parks that block's KV and recurrent state within the host cache budget when switching between prompts. Exact token-prefix matching governs reuse.

In a separate physical A/B with 21 chat tools, 23 mission tools and a new summary each turn, the first chat and mission requests paid cold prefill in both builds. The eight generated tokens matched across all six greedy requests.

| Transition | Previous build | Patched build |
|---|---:|---:|
| Return to chat, 9,348 input tokens | 0 cached, 23.60 s | 9,306 cached, 0.72 s |
| Return to mission, 14,866 input tokens | 0 cached, 41.95 s | 14,824 cached, 0.77 s |

These are wall times for synthetic non-streaming API requests on the console. Actual agent latency also depends on the prompt and tool catalogue, cache pressure and the number of tokens generated. Configuring a 64K window reserves capacity. Each request prefills the uncached tokens it actually supplies.

## Build and serve on PS5

Build as your normal Linux user. The PS5 build uses Rust/Cargo, `glslc` and `spirv-val`, targets `znver2` and defaults to fat LTO. The user needs access to the Vulkan render device. One validated setup used Linux 7.3.3, RADV and `amdgpu.gttsize=12888`. Available memory and heap limits vary with the system and the active workload.

```sh
git clone https://github.com/frudas24/RustingStrata-PS5.git
cd RustingStrata-PS5
bash tools/ps5/diagnose.sh
PS5_R2_BUILD=1 PS5_LTO=fat bash tools/ps5/build.sh
```

Set `MODEL` to the absolute path of `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`. This recipe starts the service on loopback by default and uses the sampling settings exercised in the ReopGo Snake trial. Those settings are a starting point for coding. The physical throughput measurements above use their own fixed-work or greedy contract.

```sh
MODEL='/absolute/path/to/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf'

STRATA_PS5=1 STRATA_PS5_GTT=1 STRATA_PS5_DIRECT=1 STRATA_PS5_ZERO_COPY=0 \
STRATA_PS5_SCHED=off STRATA_PS5_GEMV_WG=256 STRATA_PS5_SMALL_GEMM=0 STRATA_PS5_ATTN_WG=1024 \
STRATA_VK_NO_COOP=1 STRATA_PS5_HOST_RESERVE_MB=1536 STRATA_VK_ATTN_BUDGET=16777216 \
STRATA_PREFILL_PROTECT=0 STRATA_PS5_R11_IQ32=1 STRATA_PS5_R12_IQ_INT_TILE=0 \
STRATA_PS5_R13_LUT=off STRATA_PS5_R14_DENSE_TILE=0 \
STRATA_PS5_R15_RESIDENCY=full STRATA_PS5_R15_POOL_MB=1024 RAYON_NUM_THREADS=6 \
bash tools/ps5/run.sh serve --model "$MODEL" --alias qwen35b-ps5 \
  --addr 127.0.0.1:18089 --ctx 65536 --kv q8 --threads 6 --chunk 512 \
  --short 32 --mtp 0 --parallel 1 --fixed-experts --cache-ram 256 \
  --temp 0.1 --top-p 0.95 --top-k 30 --think true --preserve-thinking true
```

Use `http://127.0.0.1:18089/v1` and model alias `qwen35b-ps5` from an OpenAI-compatible client. For a LAN client, bind to a LAN address or `0.0.0.0:18089` and configure `STRATA_API_KEY`, or list the PS5's IP or hostname with `--allowed-hosts` for unauthenticated use on a trusted LAN. Values supplied explicitly in a request override the server's sampling defaults.

Check the startup log for `resident experts 10240/10240` and the request log for `cached` tokens. Strict FULL rejects a load that cannot meet the residency contract. Start at `--ctx 8192` when evaluating a console with less memory available. The explicit chunk, short threshold and MTP flags in this recipe override model calibration.

## Research status

| Mechanism | Status on the PS5 |
|---|---|
| R11 routed IQ32 | Physically validated and enabled in the serving preset |
| R12 IQINT64 | Validated under strict residency. The 8K campaign passed its speed gates. The 32K and 64K campaigns did not. |
| R13 LDS and R14 dense tiles | Experimental and disabled in the preset. All six R14 dense candidates missed the scored performance gates in the physical campaign. |
| R15 FULL and forced MAILBOX | Bitwise FP32 identity observed at 8K and 64K with identical placement and all experts resident. |
| R15 PARTIAL | With 9,210 of 10,240 experts resident, a numerical difference appeared at the first decode step after identical post-prefill logits. Argmax stayed equal in the measured runs. |
| R3 file-backed import and R4 hybrid scheduler | Quarantined research paths. |

Run the matching gates from the version documents when changing the build, driver, model or runtime settings. Use a separate output directory per attempt. A toolchain check or a synthetic parity pass covers its tested scope. Model quality and throughput require physical runs with the target workload.

## Documentation

- [PS5 version history](docs/PS5-VERSIONS.md) and [hardware and R1 baseline](docs/PS5.md)
- [R14 Launch2](docs/PS5-R14-LAUNCH2.md), [R14U1 serving](docs/PS5-R14U1.md) and [R15-Final](docs/PS5-R15-FINAL.md)
- [R15-Final physical validation procedure](docs/PS5-R15-FINAL-AGENT.md)
- [Model and format support](docs/MODELS.md), [CLI and APIs](docs/USAGE.md), [hosting](docs/HOSTING.md) and [calibration](docs/CALIBRATION.md)
- [Upstream RustingStrata](https://github.com/RustingStudio/RustingStrata) for desktop installation, hardware support and desktop benchmarks

## License

Original RustingStrata by Vasyl Trefilov. This fork is distributed under the [RustingStrata License 1.0](LICENSE.md).
