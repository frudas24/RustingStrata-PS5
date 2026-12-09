# Qwen4 SeedDelta residual pilot

This experiment keeps the existing IQ2 GGUF immutable. For a corresponding
Q8 tensor it computes E = W_Q8 - W_IQ2 and approximates E with an FP16
low-rank correction or a block-sparse delta with FP16, Q8 or Q4 values. A mixed-precision control
accounts for incremental Q8 bytes and block indices. It is an optimistic
storage model, not an implemented Vulkan representation.

Run on the PS5 with two GGUFs from the same source model. Record hashes of
every shard and use the first shard as each model argument.

```bash
cargo build --locked --release --example export_expert_pairs
target/release/examples/export_expert_pairs "$IQ2" "$Q8" pairs 0,10,20,30,39 0,31,63,127,191,255
OPENBLAS_NUM_THREADS=2 python3 tools/seeddelta/fit_expert_residual.py pairs fit \
    --adapter-layer 20 --adapter-rank 8 --sparse-rank 8
```

Rows are compared at the same layer, projection and expert index. The
experiment requires matching tensor dimensions. Naming and dimensions alone
cannot establish checkpoint identity.

The default metric measures matrix squared error. It corresponds to expected
activation error for inputs with identity covariance. With `--activations`,
provide per-expert FP arrays named `LAYER-PROJECTION-EXPERT.npy` with input
samples on the first axis. The objective then uses the diagonal of the input
second moment. Validate on distinct real activations and prompts before
drawing conclusions about quality.

The diagnostic GGUF uses the existing routed-expert LoRA representation,
with zero factors for unsampled experts in the selected down projection.
Its size includes those zero slots. The model applies the correction before
routing-weight combination. Vulkan uses the existing host fallback for
routed-expert LoRA, with unbatched prefill. This path is for inspection and
smoke testing. A suitable production path would need device-side application,
proven dispatch coverage, and separate 64K performance and quality results.

## First physical results

PS5, RustingStrata merge `a66eea7`, Unsloth model revision
`3260a77d6f04ad2a5b227b1915b6a1d148140fad`. Both GGUF pairs were verified
against their published SHA-256 hashes. The matrices were dequantized on
the PS5 and the vocabulary matched between IQ2 and Q8.

The pilot used 90 matrices across layers 0, 10, 20, 30 and 39 and six
expert IDs. Each percentage below is the reduction in uniform SSE against
Q8. The budget corresponds to FP16 rank 8 factors per matrix.

| Projection | Factors | FP16 blocks | Q8 blocks | Q4 blocks | Mixed Q8 control |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate | 3.82% | 6.51% | 9.49% | 13.64% | 9.00% |
| Up | 3.35% | 5.19% | 8.02% | 12.06% | 7.65% |
| Down | 3.68% | 5.83% | 8.94% | 13.33% | 9.94% |

The exported Q4 sidecars store independent 22-byte records sorted by
flattened block index. Each record holds a little-endian uint32 index,
a little-endian FP16 scale and 16 bytes of signed four-bit codes. Code
0 is in the low nibble. A block represents 32 consecutive row-major
weights. The JSON maps each sidecar to its tensor and expert. Upstream
Vulkan has no reader for this experimental format.

The separate rank-8 GGUF applies to six down experts in layer 20. The
Vulkan score smoke used identical teacher-forced token IDs for four arms
and compared against a scale-zero adapter control. Enabling the adapter
changed top-five outputs on 4 of 11 positions but changed no argmaxes.
The base, zero-adapter and enabled-adapter arms each matched Q8 argmax
on 9 of 11 positions. This case demonstrates a causal effect in serving,
with quality improvement and 64K performance still unmeasured. The Q8
checkpoint also uses different PLE precision, which this pilot did not correct.

Raw artifacts on the PS5 are under `~/rustingstrata-lab/qwen4-a66eea7`
in `residual-20261209T151056Z` and `physical-20261209T152439Z`.
