"""Shared offline model loader for chat and reproducible watermark experiments."""
import json
from pathlib import Path

import research_runtime

ROOT = Path(__file__).resolve().parents[1]


def load_local_model(lock=None, cpu=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    lock = lock or json.loads((ROOT / 'models/model-lock.json').read_text(encoding='utf-8'))
    directory = Path(lock['local_path']).resolve()
    if not directory.is_dir() or directory.parent != (ROOT / 'models').resolve():
        raise ValueError('Model must exist inside the project models directory')
    device = 'cuda' if torch.cuda.is_available() and not cpu else 'cpu'
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    common = dict(local_files_only=True, trust_remote_code=False, attn_implementation='sdpa')
    if lock.get('loading') == 'bnb-nf4-double-bf16':
        if device != 'cuda':
            raise RuntimeError('This NF4 profile requires CUDA; refusing an implicit full-size CPU load')
        from transformers import BitsAndBytesConfig, Qwen3_5ForCausalLM
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                         bnb_4bit_use_double_quant=True,
                                         bnb_4bit_compute_dtype=torch.bfloat16,
                                         llm_int8_skip_modules=[],
                                         llm_int8_enable_fp32_cpu_offload=True)
        # Keep lookup embeddings in RAM; the decoder and quantized output head use CUDA.
        placement = {'model.embed_tokens': 'cpu', 'model.layers': 0,
                     'model.norm': 0, 'lm_head': 0}
        model = Qwen3_5ForCausalLM.from_pretrained(
            directory, **common, dtype=torch.bfloat16, quantization_config=quantization,
            device_map=placement).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            directory, **common, dtype=torch.bfloat16 if device == 'cuda' else torch.float32).to(device).eval()
    return tokenizer, model, device


def chat_template_options(model_id):
    return {'enable_thinking': False} if model_id.startswith('Qwen/Qwen3') else {}
