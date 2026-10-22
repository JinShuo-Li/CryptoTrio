"""Device-neutral loader helper checks; no model loading or accelerator required."""

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

AVAILABLE = importlib.util.find_spec("torch") is not None
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from local_model import (
    device_name, max_memory_allocated_mib, memory_allocated_mib,
    model_dtype, reset_peak_memory, resolve_device, synchronize,
)
import local_model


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

    def test_mps_fallback_and_cpu_override(self):
        cuda, xpu, mps = Mock(), Mock(), Mock()
        cuda.is_available.return_value = False
        xpu.is_available.return_value = False
        mps.is_available.return_value = True
        fake = SimpleNamespace(cuda=cuda, xpu=xpu, backends=SimpleNamespace(mps=mps))
        with patch.dict(sys.modules, {"torch": fake}):
            self.assertEqual(resolve_device(), "mps")
            cuda.is_available.reset_mock()
            mps.is_available.reset_mock()
            self.assertEqual(resolve_device(cpu=True), "cpu")
            cuda.is_available.assert_not_called()
            mps.is_available.assert_not_called()
            xpu.is_available.return_value = True
            self.assertEqual(resolve_device(), "xpu")
            mps.is_available.assert_not_called()

    def test_unavailable_mps_falls_back_to_cpu(self):
        cuda, mps = Mock(), Mock()
        cuda.is_available.return_value = False
        mps.is_available.return_value = False
        with patch.dict(sys.modules, {"torch": SimpleNamespace(
            cuda=cuda, backends=SimpleNamespace(mps=mps),
        )}):
            self.assertEqual(resolve_device(), "cpu")

    def test_mps_metrics_do_not_invent_peak_memory(self):
        mps = Mock(spec=["synchronize", "current_allocated_memory"])
        mps.current_allocated_memory.return_value = 2 * 1024**2
        with patch.dict(sys.modules, {"torch": SimpleNamespace(mps=mps)}):
            self.assertEqual(device_name("mps"), "Apple GPU (MPS)")
            self.assertEqual(memory_allocated_mib("mps"), 2)
            synchronize("mps")
            mps.synchronize.assert_called_once_with()
            reset_peak_memory("mps")
            self.assertIsNone(max_memory_allocated_mib("mps"))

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


class ModelLoadingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.model_dir = root / "models/test-checkpoint"
        self.model_dir.mkdir(parents=True)
        self.lock = {"local_path": str(self.model_dir)}
        self.torch = SimpleNamespace(
            float16="fp16", bfloat16="bf16", float32="fp32", set_num_threads=Mock(),
        )
        self.transformers = SimpleNamespace(
            AutoTokenizer=Mock(), AutoModelForCausalLM=Mock(),
            Qwen3_5ForCausalLM=Mock(), BitsAndBytesConfig=Mock(),
        )
        self.addCleanup(patch.stopall)
        patch.object(local_model, "ROOT", root).start()
        self.device = patch.object(local_model, "resolve_device", return_value="mps").start()
        patch.dict(sys.modules, {"torch": self.torch, "transformers": self.transformers}).start()

    def test_mps_loads_fp16_directly_without_quantization(self):
        tokenizer, model, device = local_model.load_local_model(self.lock)
        self.assertEqual(device, "mps")
        self.assertIs(tokenizer, self.transformers.AutoTokenizer.from_pretrained.return_value)
        factory = self.transformers.AutoModelForCausalLM.from_pretrained
        kwargs = factory.call_args.kwargs
        self.assertEqual(kwargs["dtype"], "fp16")
        self.assertEqual(kwargs["device_map"], {"": "mps"})
        self.assertTrue(kwargs["local_files_only"])
        self.assertFalse(kwargs["trust_remote_code"])
        self.assertTrue(kwargs["low_cpu_mem_usage"])
        self.assertNotIn("quantization_config", kwargs)
        self.transformers.BitsAndBytesConfig.assert_not_called()
        self.assertIs(model, factory.return_value.eval.return_value)

    def test_explicit_mps_profile_uses_qwen35_text_loader(self):
        local_model.load_local_model({**self.lock, "loading": "mps-fp16"})
        self.transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()
        kwargs = self.transformers.Qwen3_5ForCausalLM.from_pretrained.call_args.kwargs
        self.assertEqual(kwargs["dtype"], "fp16")
        self.assertEqual(kwargs["device_map"], {"": "mps"})
        self.transformers.BitsAndBytesConfig.assert_not_called()

    def test_nf4_rejects_mps_and_cpu_before_loading(self):
        for device in ("mps", "cpu"):
            self.device.return_value = device
            with self.subTest(device=device), self.assertRaisesRegex(RuntimeError, "NF4 profile"):
                local_model.load_local_model({**self.lock, "loading": "bnb-nf4-double-bf16"})
        self.transformers.AutoTokenizer.from_pretrained.assert_not_called()
        self.transformers.Qwen3_5ForCausalLM.from_pretrained.assert_not_called()

    def test_mps_profile_rejects_unavailable_device_before_loading(self):
        for device in ("cpu", "cuda", "xpu"):
            self.device.return_value = device
            with self.subTest(device=device), self.assertRaisesRegex(RuntimeError, "requires.*MPS"):
                local_model.load_local_model({**self.lock, "loading": "mps-fp16"})
        self.transformers.AutoTokenizer.from_pretrained.assert_not_called()

    def test_unknown_profile_does_not_silently_load_full_weights(self):
        with self.assertRaisesRegex(ValueError, "Unsupported.*profile"):
            local_model.load_local_model({**self.lock, "loading": "misspelled-profile"})
        self.transformers.AutoTokenizer.from_pretrained.assert_not_called()

    def test_cpu_generic_loading_stays_fp32(self):
        self.device.return_value = "cpu"
        local_model.load_local_model(self.lock, cpu=True)
        factory = self.transformers.AutoModelForCausalLM.from_pretrained
        self.assertEqual(factory.call_args.kwargs["dtype"], "fp32")
        factory.return_value.to.assert_called_once_with("cpu")

    def test_nf4_cuda_and_xpu_keep_existing_placement(self):
        for device in ("cuda", "xpu"):
            self.device.return_value = device
            with self.subTest(device=device), patch.object(local_model, "install_chunked_io") as chunk:
                local_model.load_local_model({**self.lock, "loading": "bnb-nf4-double-bf16"})
                factory = self.transformers.Qwen3_5ForCausalLM.from_pretrained
                kwargs = factory.call_args.kwargs
                self.assertEqual(kwargs["dtype"], "bf16")
                self.assertIn("quantization_config", kwargs)
                self.assertEqual(kwargs["device_map"]["model.embed_tokens"], "cpu")
                if device == "cuda":
                    self.assertEqual(kwargs["device_map"]["lm_head"], 0)
                    chunk.assert_not_called()
                else:
                    self.assertEqual(kwargs["device_map"]["model.layers"], "xpu:0")
                    self.assertEqual(kwargs["device_map"]["lm_head"], "cpu")
                    chunk.assert_called_once()


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("torch", "transformers", "bitsandbytes")),
    "NF4 dependencies are required for output-head conversion checks",
)
class NF4OutputHeadTests(unittest.TestCase):
    def test_cuda_profile_converts_the_untied_output_head(self):
        import bitsandbytes
        import torch
        import transformers
        from transformers.integrations.bitsandbytes import replace_with_bnb_linear
        from transformers.quantizers.base import HfQuantizer

        class TinyModel(torch.nn.Module):
            all_tied_weights_keys = {}
            _keep_in_fp32_modules = None

            def __init__(self):
                super().__init__()
                self.decoder = torch.nn.Linear(8, 8)
                self.lm_head = torch.nn.Linear(8, 16, bias=False)

            def get_output_embeddings(self):
                return self.lm_head

        model = TinyModel()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "models/test-checkpoint"
            checkpoint.mkdir(parents=True)
            with patch.object(local_model, "ROOT", root), \
                    patch.object(local_model, "resolve_device", return_value="cuda"), \
                    patch.object(transformers.AutoTokenizer, "from_pretrained"), \
                    patch.object(transformers.Qwen3_5ForCausalLM, "from_pretrained",
                                 return_value=model) as factory:
                local_model.load_local_model({
                    "local_path": str(checkpoint), "loading": "bnb-nf4-double-bf16",
                })
                config = factory.call_args.kwargs["quantization_config"]
        skips = HfQuantizer.get_modules_to_not_convert(
            model, config.llm_int8_skip_modules, model._keep_in_fp32_modules,
        )
        converted = replace_with_bnb_linear(
            model, modules_to_not_convert=skips, quantization_config=config,
        )
        self.assertIsInstance(converted.decoder, bitsandbytes.nn.Linear4bit)
        self.assertIsInstance(converted.lm_head, bitsandbytes.nn.Linear4bit)


@unittest.skipUnless(AVAILABLE, "PyTorch is required for device helper tests")
class DeviceHelperTests(unittest.TestCase):
    def test_cpu_override_wins(self):
        self.assertEqual(resolve_device(cpu=True), "cpu")

    def test_accelerator_is_optional(self):
        self.assertIn(resolve_device(), {"cuda", "xpu", "mps", "cpu"})

    def test_mps_dtype_is_half_precision(self):
        import torch
        self.assertEqual(model_dtype("mps"), torch.float16)
        self.assertEqual(model_dtype("cpu"), torch.float32)

    def test_cpu_helpers_are_noops(self):
        synchronize("cpu")
        self.assertIsNone(device_name("cpu"))
        self.assertIsNone(memory_allocated_mib("cpu"))

    def test_generation_cache_is_disabled_on_xpu(self):
        from local_model import use_generation_cache
        self.assertFalse(use_generation_cache("xpu"))
        self.assertTrue(use_generation_cache("cuda"))
        self.assertTrue(use_generation_cache("cpu"))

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
