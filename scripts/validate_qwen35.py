"""Bounded candidate loading check; never switches the active model implicitly."""
import json
import hashlib
from pathlib import Path
import sys
import time

import research_runtime
from local_model import (
    chat_template_options, device_name, load_local_model, max_memory_allocated_mib,
    memory_allocated_mib, reset_peak_memory, synchronize, use_generation_cache,
)
from model_storage import check_parameter_storage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))


def main():
    path = ROOT / 'outputs/qwen35-loading-check.json'
    if path.exists():
        raise FileExistsError('Validation report already exists; preserve or rename it before another run')
    import torch
    import transformers
    from transformers import LogitsProcessorList, set_seed
    from app.services.synthid.gm import GMProcessor, GMDetector
    from app.services.synthid.league import LeagueProcessor, LeagueDetector
    lock = json.loads((ROOT / 'models/qwen35-candidate.json').read_text(encoding='utf-8'))
    bitsandbytes_version = None
    if lock.get('loading') == 'bnb-nf4-double-bf16':
        import bitsandbytes
        bitsandbytes_version = bitsandbytes.__version__
    from app.core.gm import load_identity
    # A fresh checkout has no identity; create one locally before loading weights.
    identity = load_identity(ROOT / 'private/gm-identity.json')
    started = time.perf_counter()
    tokenizer, model, device = load_local_model(lock)
    load_seconds = time.perf_counter() - started
    print('Model loaded; validating three short replies.', flush=True)
    expected_heads = {'Linear'} if lock.get('loading') == 'mps-fp16' else {'Linear4bit', 'ChunkedLinear'}
    if type(model.lm_head).__name__ not in expected_heads:
        raise RuntimeError('Output head does not match the selected loading profile')
    offloaded_parameters = check_parameter_storage(model)
    print(f'Offload storage verified: {len(offloaded_parameters)} backed meta parameter(s).', flush=True)
    key = bytes.fromhex(identity['watermark_key'])
    prompt = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': '请用中文简短说明数字签名和文本水印的区别。'}],
        tokenize=False, add_generation_prompt=True, **chat_template_options(lock['model_id']))
    inputs = tokenizer(prompt, return_tensors='pt').to(device)
    rows = []
    for name, processor_cls, detector_cls in [('plain', GMProcessor, GMDetector),
                                               ('tournament', GMProcessor, GMDetector),
                                               ('league', LeagueProcessor, LeagueDetector)]:
        set_seed(20261019)
        processor = processor_cls(key, inputs.input_ids.shape[1], enabled=name != 'plain')
        reset_peak_memory(device)
        synchronize(device)
        started = time.perf_counter()
        with torch.inference_mode():
            result = model.generate(**inputs, do_sample=True, temperature=1., top_k=0, top_p=1.,
                                    max_new_tokens=64, use_cache=use_generation_cache(device),
                                    pad_token_id=tokenizer.pad_token_id,
                                    logits_processor=LogitsProcessorList([processor]))
        synchronize(device)
        seconds = time.perf_counter() - started
        ids = result[0, inputs.input_ids.shape[1]:].tolist()
        text = tokenizer.decode(ids, skip_special_tokens=True)
        if not text.strip() or (name != 'plain' and processor.marked_steps == 0):
            raise RuntimeError('Empty output or watermark processor did not run')
        row = {'mechanism': name, 'text': text, 'tokens': len(ids), 'seconds': seconds,
               'marked_steps': processor.marked_steps,
               'detection': detector_cls(key).score(tokenizer.encode(text, add_special_tokens=False), tokenizer.all_special_ids),
               'allocated_mib': memory_allocated_mib(device),
               'peak_allocated_mib': max_memory_allocated_mib(device)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {'model': lock, 'load_seconds': load_seconds, 'training': False,
              'loader_sm3': hashlib.new('sm3', (ROOT / 'scripts/local_model.py').read_bytes()).hexdigest(),
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'bitsandbytes': bitsandbytes_version, 'dtype': str(next(model.parameters()).dtype),
              'device_map': getattr(model, 'hf_device_map', None),
              'offloaded_parameters': offloaded_parameters,
              'lm_head_type': type(model.lm_head).__name__,
              'gpu': device_name(device), 'device': device, 'samples': rows,
              'calibrated': False, 'purpose': 'loading and integration check, not quality evaluation'}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
