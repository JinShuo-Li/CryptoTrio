"""Device-neutral loader helper checks; no model loading or accelerator required."""

import importlib.util
from pathlib import Path
import sys
import unittest

AVAILABLE = importlib.util.find_spec("torch") is not None
if AVAILABLE:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from local_model import device_name, memory_allocated_mib, resolve_device, synchronize


@unittest.skipUnless(AVAILABLE, "PyTorch is required for device helper tests")
class DeviceHelperTests(unittest.TestCase):
    def test_cpu_override_wins(self):
        self.assertEqual(resolve_device(cpu=True), "cpu")

    def test_accelerator_is_optional(self):
        self.assertIn(resolve_device(), {"cuda", "xpu", "cpu"})

    def test_cpu_helpers_are_noops(self):
        synchronize("cpu")
        self.assertIsNone(device_name("cpu"))
        self.assertIsNone(memory_allocated_mib("cpu"))

    def test_chunked_embedding_matches_dense_lookup(self):
        import torch
        from local_model import _chunked_modules
        ChunkedEmbedding, _ = _chunked_modules()
        weight = torch.randn(10, 4)
        module = ChunkedEmbedding(weight, chunks=3, device="cpu")
        ids = torch.tensor([[0, 3, 9, 5]])
        self.assertTrue(torch.allclose(module(ids), torch.nn.functional.embedding(ids, weight)))

    def test_chunked_linear_matches_dense_linear(self):
        import torch
        from local_model import _chunked_modules
        _, ChunkedLinear = _chunked_modules()
        weight = torch.randn(10, 3)
        bias = torch.randn(10)
        module = ChunkedLinear(weight, bias, chunks=3, device="cpu")
        inputs = torch.randn(2, 5, 3)
        self.assertTrue(torch.allclose(module(inputs), torch.nn.functional.linear(inputs, weight, bias)))


if __name__ == "__main__":
    unittest.main()
