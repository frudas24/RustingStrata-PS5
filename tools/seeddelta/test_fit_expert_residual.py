import tempfile
import unittest
from pathlib import Path

import numpy as np

from fit_expert_residual import block_remaining, energy, fit, mixed_precision_remaining, write_adapter


class ResidualPilotTest(unittest.TestCase):
    def test_recovers_exact_low_rank_up_to_factor_rounding(self):
        rng = np.random.default_rng(10)
        delta = rng.normal(size=(20, 3)).astype(np.float32) @ rng.normal(size=(3, 32)).astype(np.float32)
        scale = np.linspace(0.1, 2, 32, dtype=np.float32)
        a, b = fit(delta, 3, rng, scale)
        error = energy((delta - b.astype(np.float32) @ a.astype(np.float32)) * scale)
        self.assertLess(error / energy(delta * scale), 1e-6)

    def test_same_budget_controls(self):
        delta = np.zeros((2, 256), dtype=np.float32)
        delta[1, :32] = 1
        scale = np.ones(256, dtype=np.float32)
        self.assertEqual(block_remaining(delta, scale, 67), (32, 0))
        self.assertEqual(block_remaining(delta, scale, 68), (0, 68))
        error, size = block_remaining(delta, scale, 22, bits=4)
        self.assertEqual(size, 22)
        self.assertLess(error, 1e-5)
        meta = {"teacher_row_bytes": 272, "base_row_bytes": 66, "cols": 256}
        self.assertEqual(mixed_precision_remaining(delta, scale, meta, 209), (32, 0))
        self.assertEqual(mixed_precision_remaining(delta, scale, meta, 210), (0, 210))

    def test_q4_sidecar_roundtrip(self):
        delta = np.zeros((1, 256), dtype=np.float32)
        delta[0, 32:64] = np.tile([-1, 1], 16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "block.q4delta"
            error, size = block_remaining(delta, np.ones(256), 22, bits=4, save=path)
            data = path.read_bytes()
        self.assertEqual(len(data), size)
        self.assertEqual(int.from_bytes(data[:4], "little"), 1)
        scale = np.frombuffer(data[4:6], "<f2")[0]
        packed = np.frombuffer(data[6:], np.uint8)
        codes = np.stack([packed & 15, packed >> 4], axis=1).reshape(-1).astype(np.int8)
        codes[codes >= 8] -= 16
        reconstructed = np.zeros_like(delta)
        reconstructed[0, 32:64] = codes.astype(np.float32) * float(scale)
        self.assertAlmostEqual(error, energy(delta - reconstructed), places=10)

    def test_adapter_preserves_expert_indices_and_storage_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "adapter.gguf"
            a = np.ones((2, 4), dtype="<f2")
            b = np.ones((3, 2), dtype="<f2")
            write_adapter(output, 9, [({"experts": 4, "expert": 2}, {}, a, b)])
            data = output.read_bytes()
            self.assertTrue(data.startswith(b"GGUF"))
            actual_a = np.frombuffer(data[-128:-64], "<f2").reshape(4, 2, 4)
            np.testing.assert_array_equal(actual_a[2], a)
            self.assertEqual(np.count_nonzero(actual_a), a.size)


if __name__ == "__main__":
    unittest.main()
