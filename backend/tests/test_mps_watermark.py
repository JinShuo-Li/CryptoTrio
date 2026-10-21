"""Small MPS integration checks with random weights; never download a model."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import local_model

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "cryptography"))
MPS_AVAILABLE = False
if AVAILABLE:
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        LogitsProcessorList, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM,
    )
    from app.services.synthid.gm import GMProcessor
    from app.services.synthid.league import LeagueProcessor
    from app.services.synthid.hybrid import HybridProcessor
    MPS_AVAILABLE = torch.backends.mps.is_available()


@unittest.skipUnless(MPS_AVAILABLE, "Apple MPS and optional research dependencies required")
class MPSWatermarkTests(unittest.TestCase):
    def test_sampling_processors_match_cpu_distribution(self):
        ids = torch.tensor([[63, 1, 2, 3, 4]])
        scores = torch.linspace(-2, 2, 64).reshape(1, -1)
        for processor_cls in (GMProcessor, LeagueProcessor, HybridProcessor):
            with self.subTest(processor=processor_cls.__name__):
                cpu = processor_cls(bytes(range(32)), 1, top_k=16, top_p=.95)(ids, scores)
                processor = processor_cls(bytes(range(32)), 1, top_k=16, top_p=.95)
                actual = processor(ids.to("mps"), scores.to("mps"))
                self.assertEqual(actual.device.type, "mps")
                self.assertTrue(torch.allclose(actual.softmax(-1).cpu(), cpu.softmax(-1), atol=1e-5))
                self.assertEqual(processor.marked_steps, 1)

    def test_tiny_qwen_generation_with_hybrid_watermark(self):
        torch.manual_seed(42)
        config = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, max_position_embeddings=128,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )
        config._attn_implementation = "sdpa"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "models/tiny-qwen"
            checkpoint.mkdir(parents=True)
            Qwen3ForCausalLM(config).save_pretrained(checkpoint)
            vocab = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2}
            vocab.update({f"token-{index}": index for index in range(3, 64)})
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[PAD]")),
                pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]",
            )
            tokenizer.save_pretrained(checkpoint)
            with patch.object(local_model, "ROOT", root):
                _, model, device = local_model.load_local_model({"local_path": str(checkpoint)})
            self.assertEqual(device, "mps")
            self.assertEqual(next(model.parameters()).dtype, torch.float16)
        ids = torch.tensor([[1, 3, 5]], device="mps")
        processor = HybridProcessor(bytes(range(32)), ids.shape[1], top_k=16)
        with torch.inference_mode():
            output = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                min_new_tokens=8, max_new_tokens=8, do_sample=True,
                temperature=1.0, top_k=0, top_p=1.0,
                logits_processor=LogitsProcessorList([processor]),
            )
        torch.mps.synchronize()
        self.assertEqual(output.device.type, "mps")
        self.assertEqual(output.shape[1], ids.shape[1] + 8)
        self.assertGreater(processor.marked_steps, 0)


if __name__ == "__main__":
    unittest.main()
