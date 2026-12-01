# R5 packed Q8 attention at 64K on PS5

The PS5 serving recipe selects the existing R5 attention shader with `STRATA_PS5_ATTN_WG=1024`. It uses the same Q8 KV representation as the previous recipe. The R5 shader loads packed pairs while filling the shared K/V tile. Select `STRATA_PS5_ATTN_WG=0` in the manual recipe to reproduce the old control.

## Physical comparison

One PS5, AMD GFX1013 with RADV, engine 1.4.1 with the serving-cache patches, and Qwen3.6-35B-A3B UD-Q2_K_XL. All arms used 65,536 context capacity, 65,024 prompt tokens, 32 fixed decode tokens, all 10,240 experts resident, one Vulkan device, six CPU threads, chunk 512, Q8 K and V, no MTP, and an expert pool cap of 1,024 MiB. R11 IQ32 was on. The R12 integer tile, R13 LUT, R14 dense tile and R4 scheduler were off.

The end-to-end benchmark used a separate process and one measured repetition per arm in A/B/B/A order. The only changed setting was `STRATA_PS5_ATTN_WG`. A used zero, which selects `attn_prefill_tile` at 1,024 threads. B used 1,024, which selected `attn_prefill_ps5_1024` and emitted the R5 dispatch marker. The benchmark did not enable Vulkan timestamp profiling.

| Arm | Shader | Prefill (tok/s) | Fixed decode (tok/s) |
|---|---|---:|---:|
| A1 | Original | 152.5 | 62.3 |
| B1 | R5 packed | 164.9 | 63.1 |
| B2 | R5 packed | 164.8 | 62.0 |
| A2 | Original | 152.5 | 63.0 |

Mean prefill rose from **152.5 to 164.85 tok/s (+8.10%)**, with **+8.13%** and **+8.07%** in the paired comparisons. That saves approximately **32 seconds** on the 65,024-token prefill. Mean decode was 62.65 versus 62.55 tok/s.

Each arm produced 33 full FP32 rows across the 248,320-token vocabulary. All four files matched byte for byte, with SHA-256 `27e2127c06bc63165e9ee659c1f062931ff09f9386fa4144c5f0fd3603192896`. Input hashes also matched before and after the campaign.

## Isolated attention control

The isolated test used 512 queries at position 64,512, 16 Q heads, two KV heads and head dimension 256. The original and R5 shaders both used 1,024 threads and the same 16,777,216 query-key-pair slicing budget. Twenty samples per shader in A/B/B/A gave median block times of **462.99 ms** and **413.97 ms**, respectively. All four 8 MiB FP32 outputs matched. This compares the two complete shaders. The test does not attribute every saved cycle to pair loading.

These results cover the named model, Q8 configuration, hardware and workload. They do not establish the speedup at other prompt lengths, with other KV formats, or in warm agent turns that reuse a cached prefix.

Evidence directories on the PS5, relative to the serving user's home:

- `rustingstrata-lab/ps5-attn-wg-audit/packed-abba-20261201T230642Z/` holds the isolated runs.
- `rustingstrata-lab/ps5-attn-wg-audit/packed-e2e-64k-20261201T230812Z/` holds the full benchmark commands, logs, dumps and summary.
