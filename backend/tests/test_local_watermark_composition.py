"""Exercise the real composition with a deterministic model double, no GPU."""
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from local_watermark import ChatModel


class CompositionTests(unittest.TestCase):
    def test_generation_then_lexical_and_detection_of_final_text(self):
        import torch
        from app.services.watermark.features import IndependentFeatureWatermarker
        from app.services.synthid.hybrid import HybridDetector
        from transformers import BatchEncoding
        text = (Path(__file__).resolve().parents[1] / 'examples/sample.txt').read_text(encoding='utf-8')
        model = ChatModel.__new__(ChatModel)
        model.torch = torch
        model.model = Mock()
        model.model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])
        model.model.generation_config.eos_token_id = 5
        model.tokenizer = Mock()
        model.tokenizer.return_value = BatchEncoding({'input_ids': torch.tensor([[1, 2]])})
        model.tokenizer.decode.return_value = text
        model.tokenizer.encode.return_value = [3, 4, 5]
        model.tokenizer.all_special_ids = [5]
        model.tokenizer.pad_token_id = 0
        model.lock = {'model_id': 'Qwen/Qwen3.5-9B'}
        model.device = 'cpu'
        model.detector_only = False
        model.key = bytes(range(32))
        model.detector = HybridDetector(model.key)
        model.lexical = IndependentFeatureWatermarker(bytes(range(32)))
        model.status = Mock(return_value={})
        model.detect = Mock(return_value={})
        expected = model.lexical.embed(text)
        for first in (False, True):
            for second in (False, True):
                result = model.reply([{'role': 'user', 'content': 'test'}], first, 512, second)
                self.assertEqual(result['text'], expected.text if second else text)
                self.assertEqual(result['applied_edits'], expected.applied_edits if second else 0)
                model.detect.assert_called_with(result['text'])
                processor = model.model.generate.call_args.kwargs['logits_processor'][0]
                self.assertEqual(processor.enabled, first)


if __name__ == '__main__':
    unittest.main()
