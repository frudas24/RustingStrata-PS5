#!/usr/bin/env python3
"""Fit low-rank Q8-minus-IQ2 corrections and build a diagnostic down-only adapter."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def fit(delta, rank, rng, scale):
    weighted = delta * scale
    probe = rng.standard_normal((weighted.shape[1], min(rank + 12, min(weighted.shape))), dtype=np.float32)
    basis, _ = np.linalg.qr(weighted @ probe, mode="reduced")
    for _ in range(2):
        right, _ = np.linalg.qr(weighted.T @ basis, mode="reduced")
        basis, _ = np.linalg.qr(weighted @ right, mode="reduced")
    u, singular, v = np.linalg.svd(basis.T @ weighted, full_matrices=False)
    share = np.sqrt(singular[:rank])
    a = ((share[:, None] * v[:rank]) / scale).astype("<f2")
    b = ((basis @ u[:, :rank]) * share).astype("<f2")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("non-finite residual factors")
    return a, b


def energy(rows):
    return float(np.einsum("ij,ij->", rows, rows, dtype=np.float64))


def block_remaining(delta, scale, budget, bits=16, block=32, save=None):
    """Store a uint32 index plus either FP16 values or a scale and signed codes."""
    cost = 4 + block * bits // 8 + (2 if bits < 16 else 0)
    weighted = delta * scale
    blocks = weighted.reshape(-1, block)
    remaining = energy(weighted)
    count = min(budget // cost, len(blocks))
    if count == 0:
        return remaining, 0
    norms = np.einsum("ij,ij->i", blocks, blocks, dtype=np.float64)
    idx = np.argpartition(norms, -count)[-count:]
    exact = delta.reshape(-1, block)[idx]
    scale_blocks = np.broadcast_to(scale, delta.shape).reshape(-1, block)[idx]
    if bits == 16:
        corrected = exact.astype("<f2").astype(np.float32)
    else:
        max_code = (1 << (bits - 1)) - 1
        step = (np.max(np.abs(exact), axis=1, keepdims=True) / max_code).astype("<f2").astype(np.float32)
        codes = np.rint(exact / np.where(step == 0, 1, step)).clip(-max_code, max_code)
        corrected = codes * step
        if save is not None:
            if bits != 4 or block != 32:
                raise ValueError("the sidecar requires 32-element Q4 blocks")
            order = np.argsort(idx)
            codes = codes[order].astype(np.int8).view(np.uint8) & 15
            packed = codes[:, ::2] | (codes[:, 1::2] << 4)
            records = np.empty(count, dtype=[("index", "<u4"), ("scale", "<f2"), ("codes", "u1", 16)])
            records["index"] = idx[order]
            records["scale"] = step[order, 0]
            records["codes"] = packed
            with save.open("xb") as output:
                output.write(records.tobytes())
    error = (exact - corrected) * scale_blocks
    return max(0.0, remaining - float(norms[idx].sum()) + energy(error)), count * cost


def mixed_precision_remaining(delta, scale, meta, budget):
    """Optimistic matched-budget control: replace aligned 256-element blocks with teacher bytes."""
    width = 256
    cost = 4 + width * (meta["teacher_row_bytes"] - meta["base_row_bytes"]) // meta["cols"]
    if delta.shape[1] % width or cost <= 4:
        return None, 0
    rows = (delta * scale).reshape(-1, width)
    norms = np.einsum("ij,ij->i", rows, rows, dtype=np.float64)
    count = min(budget // cost, len(norms))
    recovered = float(np.partition(norms, -count)[-count:].sum()) if count else 0.0
    return max(0.0, float(norms.sum()) - recovered), count * cost


def write_adapter(path, layer, factors):
    row, _, first_a, first_b = factors[0]
    rank, cols = first_a.shape
    rows, _ = first_b.shape
    experts = row["experts"]
    a = np.zeros((experts, rank, cols), dtype="<f2")
    b = np.zeros((experts, rows, rank), dtype="<f2")
    for meta, _, down_a, down_b in factors:
        a[meta["expert"]] = down_a
        b[meta["expert"]] = down_b

    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 2, 1))
    header.extend(string("adapter.lora.alpha"))
    header.extend(struct.pack("<If", 6, float(rank)))
    offset = 0
    for suffix, data in [("a", a), ("b", b)]:
        header.extend(string(f"blk.{layer}.ffn_down_exps.weight.lora_{suffix}"))
        # GGUF records dimensions from the contiguous axis outwards.
        header.extend(struct.pack("<I3QIQ", 3, *data.shape[::-1], 1, offset))
        offset += (data.nbytes + 31) & ~31
    with path.open("xb") as output:
        output.write(header)
        output.write(bytes(-len(header) % 32))
        for data in (a, b):
            output.write(data.tobytes())
            output.write(bytes(-data.nbytes % 32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--activations", type=Path, help="Optional per-expert calibration arrays (rows are input samples)")
    parser.add_argument("--adapter-layer", type=int)
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--sparse-rank", type=int, help="Export Q4 blocks at this low-rank-equivalent budget")
    args = parser.parse_args()
    if not args.ranks or min(args.ranks) < 1:
        parser.error("ranks must be positive")
    if args.adapter_layer is not None and args.adapter_rank not in args.ranks:
        parser.error("adapter rank must be in the sweep")
    if args.sparse_rank is not None and args.sparse_rank not in args.ranks:
        parser.error("sparse rank must be in the sweep")
    args.out.mkdir()
    rng = np.random.default_rng(args.seed)
    results = []
    adapter = []
    for meta in json.loads((args.pairs / "manifest.json").read_text()):
        shape = (meta["rows"], meta["cols"])
        control, teacher = [
            np.fromfile(args.pairs / meta[key], dtype="<f4").reshape(shape)
            for key in ("base", "teacher")
        ]
        delta = teacher - control
        scale = np.ones(shape[1], dtype=np.float32)
        if args.activations:
            name = f"{meta['layer']}-{meta['projection']}-{meta['expert']}.npy"
            values = np.load(args.activations / name, allow_pickle=False)
            if values.ndim != 2 or values.shape[1] != shape[1] or not len(values) or not np.isfinite(values).all():
                raise ValueError(f"invalid calibration activations: {name}")
            scale = np.maximum(np.sqrt(np.square(values, dtype=np.float64).mean(axis=0)), 1e-6).astype(np.float32)
        baseline = energy(delta * scale)
        for rank in args.ranks:
            if rank > min(shape):
                raise ValueError(f"rank {rank} exceeds matrix dimensions {shape}")
            a, b = fit(delta, rank, rng, scale)
            correction = b.astype(np.float32) @ a.astype(np.float32)
            residual = energy((delta - correction) * scale)
            budget = a.nbytes + b.nbytes
            blocks, sparse_bytes = block_remaining(delta, scale, budget)
            q8, q8_bytes = block_remaining(delta, scale, budget, bits=8)
            sparse_path = None
            if rank == args.sparse_rank:
                sparse_path = args.out / f"{meta['layer']}-{meta['projection']}-{meta['expert']}.q4delta"
            q4, q4_bytes = block_remaining(delta, scale, budget, bits=4, save=sparse_path)
            sparse_name = sparse_path.name if sparse_path is not None and q4_bytes else None
            mixed, mixed_bytes = mixed_precision_remaining(delta, scale, meta, budget)
            record = dict(meta, rank=rank, factor_bytes=budget,
                          mixed_bytes=mixed_bytes, mixed_sse=mixed,
                          mixed_recovery=1 - mixed / baseline if mixed is not None and baseline else None,
                          sparse_bytes=sparse_bytes,
                          sparse_q8_sse=q8, sparse_q8_bytes=q8_bytes,
                          sparse_q4_sse=q4, sparse_q4_bytes=q4_bytes, sparse_q4_file=sparse_name,
                          baseline_sse=baseline, low_rank_sse=residual, sparse_sse=blocks,
                          low_rank_recovery=1 - residual / baseline if baseline else None,
                          sparse_recovery=1 - blocks / baseline if baseline else None)
            results.append(record)
            if meta["layer"] == args.adapter_layer and meta["projection"] == "down" and rank == args.adapter_rank:
                adapter.append((meta, record, a, b))
    if args.adapter_layer is not None:
        if not adapter:
            raise ValueError("selected layer has no exported down experts")
        write_adapter(args.out / "diagnostic-down.gguf", args.adapter_layer, adapter)
    aggregates = []
    for projection in sorted({row["projection"] for row in results}):
        for rank in sorted(set(args.ranks)):
            group = [row for row in results if row["projection"] == projection and row["rank"] == rank]
            baseline = sum(row["baseline_sse"] for row in group)
            methods = {}
            for method in ("low_rank", "sparse", "sparse_q8", "sparse_q4", "mixed"):
                eligible = [row for row in group if row[f"{method}_sse"] is not None]
                denom = sum(row["baseline_sse"] for row in eligible)
                remaining = sum(row[f"{method}_sse"] for row in eligible)
                methods[method] = {"samples": len(eligible), "recovery": 1 - remaining / denom if denom else None}
            aggregates.append({"projection": projection, "rank": rank, "baseline_sse": baseline, "methods": methods})
    report = {
        "metric": "activation-diagonal weighted matrix residual SSE" if args.activations else "uniform matrix residual SSE",
        "seed": args.seed,
        "aggregates": aggregates,
        "adapter_experts": [x[0]["expert"] for x in adapter],
        "results": results,
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
