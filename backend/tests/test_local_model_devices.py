"""Device-neutral loader helper checks; no model loading or accelerator required."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

AVAILABLE = importlib.util.find_spec("torch") is not None
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from local_model import (
    device_name, max_memory_allocated_mib, memory_allocated_mib,
    reset_peak_memory, resolve_device, synchronize,
)


class DeviceRoutingTests(unittest.TestCase):
    def test_cuda_has_priority_over_xpu(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        xpu = Mock()
        xpu.is_available.return_value = True
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda, xpu=xpu)}):
            self.assertEqual(resolve_device(), "cuda")
            xpu.is_available.assert_not_called()

    def test_xpu_is_used_when_cuda_is_unavailable(self):
        cuda = Mock()
        cuda.is_available.return_value = False
        xpu = Mock()
        xpu.is_available.return_value = True
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda, xpu=xpu)}):
            self.assertEqual(resolve_device(), "xpu")
            self.assertEqual(resolve_device(cpu=True), "cpu")

    def test_cpu_fallback_without_xpu_api(self):
        cuda = Mock()
        cuda.is_available.return_value = False
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}):
            self.assertEqual(resolve_device(), "cpu")
            self.assertIsNone(device_name("cpu"))
            self.assertIsNone(memory_allocated_mib("cpu"))
            synchronize("cpu")
            cuda.synchronize.assert_not_called()

    def test_metrics_and_synchronization_use_the_selected_backend(self):
        for device in ("cuda", "xpu"):
            cuda, xpu = Mock(), Mock()
            backend = cuda if device == "cuda" else xpu
            backend.get_device_name.return_value = device + "-test"
            backend.memory_allocated.return_value = 2 * 1024**2
            backend.max_memory_allocated.return_value = 3 * 1024**2
            with self.subTest(device=device), patch.dict(
                sys.modules, {"torch": SimpleNamespace(cuda=cuda, xpu=xpu)},
            ):
                self.assertEqual(device_name(device), device + "-test")
                self.assertEqual(memory_allocated_mib(device), 2)
                self.assertEqual(max_memory_allocated_mib(device), 3)
                synchronize(device)
                reset_peak_memory(device)
                backend.synchronize.assert_called_once_with()
                backend.reset_peak_memory_stats.assert_called_once_with()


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
