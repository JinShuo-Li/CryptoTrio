"""Generate six B-group texts once, using unchanged prompts and Hybrid watermarking."""

import argparse
import csv
import json
from pathlib import Path
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'outputs/four-group-last18-20261021'
sys.path.insert(0, str(PREVIOUS))
import run_study_v4 as common

LABELS = {'short': '短篇', 'medium': '中篇', 'long': '长篇'}


def original_tasks():
    source = PREVIOUS / 'last18-prompts-v4.jsonl'
    prior = json.loads((PREVIOUS / 'A-last18/protocol.json').read_text(encoding='utf-8'))
    if common.digest(source.read_bytes()) != prior['manifest_sm3']:
        raise RuntimeError('Original prompt manifest changed')
    if common.digest((PREVIOUS / 'run_study_v4.py').read_bytes()) != prior['runner_sm3']:
        raise RuntimeError('Original shared runner changed')
    for filename, expected in prior['source_sm3'].items():
        if common.digest((ROOT / filename).read_bytes()) != expected:
            raise RuntimeError('Shared generation source changed: ' + filename)
    lines = [line for line in source.read_bytes().splitlines(keepends=True)
             if json.loads(line)['theme_id'] in {'culture-travel'}]
    tasks = [json.loads(line) for line in lines]
    if (len(tasks) != 6 or len({task['id'] for task in tasks}) != 6
            or len({task['family'] for task in tasks}) != 2
            or any(sum(task['length'] == length for task in tasks) != 2 for length in LABELS)):
        raise RuntimeError('Expected two families with three lengths each')
    return b''.join(lines), tasks, prior


def prepare_protocol():
    from app.services.synthid.gm import watermark_key_id
    from app.services.synthid.hybrid import PROFILE
    manifest, tasks, prior = original_tasks()
    lock = json.loads((ROOT / 'models/model-lock.json').read_text(encoding='utf-8'))
    model_info = {name: lock.get(name) for name in prior['model']}
    if model_info != prior['model']:
        raise RuntimeError('Model configuration differs from the previous run')
    tokenizer_digest = common.digest((Path(lock['local_path']) / 'tokenizer.json').read_bytes())
    if tokenizer_digest != prior['tokenizer_sm3']:
        raise RuntimeError('Tokenizer differs from the previous run')
    key = bytes.fromhex(json.loads((ROOT / 'private/gm-identity.json').read_text(encoding='utf-8'))['watermark_key'])
    if len(key) != 32:
        raise RuntimeError('Expected the existing 32-byte local watermark key')
    previous_b = ROOT / 'outputs/four-group-B-last12-20261021'
    previous_b_protocol = json.loads((previous_b / 'protocol.json').read_text(encoding='utf-8'))
    if (common.digest((previous_b / 'run_b_last12.py').read_bytes()) != previous_b_protocol['runner_sm3']
            or model_info != previous_b_protocol['model']
            or prior['sampling'] != previous_b_protocol['sampling']
            or tokenizer_digest != previous_b_protocol['tokenizer_sm3']
            or watermark_key_id(key) != previous_b_protocol['watermark_key_id']
            or PROFILE != previous_b_protocol['watermark_profile']):
        raise RuntimeError('Model, sampling, tokenizer or watermark differs from the previous B run')
    protocol = {
        'schema': 'four-group-B-single-generation-no-length-validation-v1',
        'group': 'B', 'planned': 6, 'model': model_info,
        'sampling': prior['sampling'], 'tokenizer_sm3': tokenizer_digest,
        'generation_watermark': True, 'lexical_watermark': False,
        'watermark_profile': PROFILE, 'watermark_key_id': watermark_key_id(key),
        'source_sm3': prior['source_sm3'], 'shared_runner_sm3': prior['runner_sm3'],
        'runner_sm3': common.digest(Path(__file__).read_bytes()),
        'source_manifest_sm3': prior['manifest_sm3'], 'manifest_sm3': common.digest(manifest),
        'continuation_of': 'outputs/four-group-B-last12-20261021',
        'previous_B_runner_sm3': previous_b_protocol['runner_sm3'],
        'prompt_policy': 'Exact original JSONL rows for theme 4; no prompt changes',
        'length_validation': False, 'selection': 'None; retain the only generated output',
        'attempts_per_task': 1, 'regenerations': 0, 'seed_rule': 'Original task.seed without retry offsets',
        'text_transformations': 'None; decode saved output tokens with skip_special_tokens=True',
        'output_budget': 'Original per-task maximum; no minimum-token or EOS suppression',
        'cpu_lookup': True, 'detection_scores_used': False, 'detectors_run': False,
        'protocol_override': 'User explicitly requested no length validation for this B run',
        'A_comparison': 'Prompts and base seeds match A attempt 1; prior exported A may use later retries',
    }
    path = HERE / 'protocol.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != protocol:
            raise RuntimeError('Frozen B-run protocol differs')
        if (HERE / 'prompts.jsonl').read_bytes() != manifest:
            raise RuntimeError('Frozen B prompts differ')
    else:
        with (HERE / 'prompts.jsonl').open('xb') as stream:
            stream.write(manifest)
        common.write_json(path, protocol)
    return tasks, protocol, lock, key


def save_summary(records, finished):
    common.write_json(HERE / 'summary.json', {
        'updated_utc': common.utcnow(), 'group': 'B', 'planned': 6,
        'completed': len(records), 'finished': finished,
        'length_validation': False, 'selection': 'none',
        'generation_watermark': True, 'lexical_watermark': False,
        'detection_scores_used': False, 'records': records,
    })


def generate():
    tasks, protocol, lock, key = prepare_protocol()
    import torch
    import transformers
    from transformers import LogitsProcessorList, StoppingCriteria, StoppingCriteriaList, set_seed
    from app.services.synthid.hybrid import HybridProcessor
    from local_model import load_local_model, chat_template_options, synchronize, device_name

    (HERE / 'records').mkdir(exist_ok=True)
    (HERE / 'texts').mkdir(exist_ok=True)
    print('Loading offline model; B group, Hybrid enabled, six one-shot outputs', flush=True)
    tokenizer, model, device = load_local_model(lock)
    if device != 'cuda':
        raise RuntimeError('Expected the unchanged CUDA NF4/BF16 configuration')
    lookup = common.install_cpu_lookup(model)
    common.write_json(HERE / 'runtime.json', {
        'started_utc': common.utcnow(), 'python': sys.version,
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'device': device, 'gpu': device_name(device), 'embedding': lookup,
    })
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    completed = []
    for task in tasks:
        record_path = HERE / 'records' / f'B_{task["id"]}.json'
        filename = f'B_{task["theme"]}_{task["title"]}_{LABELS[task["length"]]}.txt'
        body_path = HERE / 'texts' / filename
        token_path = HERE / 'records' / f'B_{task["id"]}.tokens.json'
        if record_path.exists():
            record = json.loads(record_path.read_text(encoding='utf-8'))
            if (common.digest(body_path.read_bytes()) != record['text_sm3']
                    or record['prompt_sm3'] != common.digest(task['prompt'].encode('utf-8'))
                    or record['seed'] != task['seed'] or not record['generation_watermark']):
                raise RuntimeError('Existing completed record differs')
            completed.append(record)
            continue
        if body_path.exists() or token_path.exists():
            raise RuntimeError('Partial output requires inspection; do not silently regenerate')
        rendered = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': task['prompt']}], tokenize=False,
            add_generation_prompt=True, **chat_template_options(lock['model_id']))
        inputs = tokenizer(rendered, return_tensors='pt').to(device)
        set_seed(task['seed'])
        processor = HybridProcessor(key, inputs.input_ids.shape[1], enabled=True,
                                    temperature=0.8, top_k=40, top_p=0.95)
        started = time.perf_counter()
        last_heartbeat = [started]

        class Heartbeat(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                now = time.perf_counter()
                if now - last_heartbeat[0] >= 30:
                    common.write_json(HERE / 'progress.json', {
                        'utc': common.utcnow(), 'group': 'B', 'task': task['id'],
                        'completed': len(completed), 'planned': 6,
                        'generated_tokens': input_ids.shape[1] - inputs.input_ids.shape[1],
                        'watermark_marked_steps': processor.marked_steps,
                        'elapsed_seconds': round(now - started, 2),
                    })
                    last_heartbeat[0] = now
                return False

        common.write_json(HERE / 'progress.json', {
            'utc': common.utcnow(), 'task': task['id'], 'completed': len(completed),
            'planned': 6, 'group': 'B', 'generation_watermark': True,
        })
        print(f'START B_{task["id"]} seed={task["seed"]} watermark=True', flush=True)
        with torch.inference_mode():
            output = model.generate(
                **inputs, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                repetition_penalty=1.0, min_new_tokens=task.get('min_new_tokens', 0),
                max_new_tokens=task['max_new_tokens'], pad_token_id=tokenizer.pad_token_id,
                use_cache=True, logits_processor=LogitsProcessorList([processor]),
                stopping_criteria=StoppingCriteriaList([Heartbeat()]))
        synchronize(device)
        elapsed = time.perf_counter() - started
        raw_ids = output[0, inputs.input_ids.shape[1]:].tolist()
        text = tokenizer.decode(raw_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        body_path.write_bytes(text.encode('utf-8'))
        common.write_json(token_path, raw_ids)
        record = {
            'id': task['id'], 'group': 'B', 'family': task['family'], 'theme': task['theme'],
            'title': task['title'], 'length': task['length'], 'attempt': 1, 'seed': task['seed'],
            'prompt_sm3': common.digest(task['prompt'].encode('utf-8')),
            'text_file': 'texts/' + filename, 'token_file': 'records/' + token_path.name,
            'text_sm3': common.digest(body_path.read_bytes()), 'generated_tokens': len(raw_ids),
            'generation_seconds': round(elapsed, 3), 'ended_with_eos': bool(raw_ids and raw_ids[-1] in eos),
            'generation_watermark': processor.enabled, 'lexical_watermark': False,
            'watermark_profile': protocol['watermark_profile'],
            'watermark_key_id': protocol['watermark_key_id'],
            'watermark_marked_steps': processor.marked_steps,
            'watermark_repeated_steps': processor.repeated_steps,
            'length_validation': False, 'selection': 'none', 'body_transformations': 'none',
            'recorded_utc': common.utcnow(),
        }
        common.write_json(record_path, record)
        completed.append(record)
        save_summary(completed, len(completed) == len(tasks))
        print(f'END B_{task["id"]} tokens={len(raw_ids)} marked_steps={processor.marked_steps} '
              f'seconds={elapsed:.1f} eos={record["ended_with_eos"]}', flush=True)
    save_summary(completed, True)
    common.write_json(HERE / 'progress.json', {
        'utc': common.utcnow(), 'group': 'B', 'completed': len(completed),
        'planned': 6, 'finished': True, 'generation_watermark': True,
    })
    print(f'FINISHED B={len(completed)}/6; no length validation or regeneration', flush=True)


def package():
    tasks, protocol, lock, key = prepare_protocol()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(lock['local_path'], local_files_only=True, trust_remote_code=False)
    summary = json.loads((HERE / 'summary.json').read_text(encoding='utf-8'))
    if not summary['finished'] or summary['completed'] != 6:
        raise RuntimeError('All six tasks must finish before export')
    records = summary['records']
    if [record['id'] for record in records] != [task['id'] for task in tasks]:
        raise RuntimeError('Unexpected task coverage')
    prepared = []
    for task, record in zip(tasks, records):
        body = (HERE / record['text_file']).read_bytes()
        raw_ids = json.loads((HERE / record['token_file']).read_text(encoding='utf-8'))
        if (common.digest(body) != record['text_sm3']
                or tokenizer.decode(raw_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) != body.decode('utf-8')
                or record['prompt_sm3'] != common.digest(task['prompt'].encode('utf-8'))
                or record['seed'] != task['seed'] or record['attempt'] != 1
                or not record['generation_watermark'] or record['lexical_watermark']
                or record['watermark_marked_steps'] <= 0
                or record['watermark_key_id'] != protocol['watermark_key_id']):
            raise RuntimeError('Raw body, prompt, seed or watermark audit failed')
        prepared.append((Path(record['text_file']).name, body))
    if len(list((HERE / 'texts').glob('*.txt'))) != 6:
        raise RuntimeError('Expected exactly six TXT bodies')
    archive_path = HERE / 'B组_第四主题_6篇_生成水印.zip'
    with zipfile.ZipFile(archive_path, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, body in prepared:
            archive.writestr(name, body)
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != 6:
            raise RuntimeError('ZIP integrity check failed')
        if any(archive.read(name) != body for name, body in prepared):
            raise RuntimeError('ZIP body differs from raw output')
    with (HERE / 'article-index.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    common.write_json(HERE / 'verification.json', {
        'verified_utc': common.utcnow(), 'count': 6, 'group': 'B',
        'original_prompts_unchanged': True, 'original_sampling_and_model_unchanged': True,
        'raw_token_decode_and_sm3_match': True, 'archive_bytes_match': True,
        'generation_watermark': True, 'all_outputs_have_marked_steps': True,
        'lexical_watermark': False, 'length_validation': False, 'regenerations': 0,
        'detectors_run': False, 'quality_selection': False,
        'formal_human_quality_review': 'not performed',
        'eos_completed': sum(record['ended_with_eos'] for record in records),
        'archive': archive_path.name,
    })
    print(json.dumps({'count': 6, 'archive': str(archive_path),
                      'all_watermark_enabled': True, 'length_validation': False,
                      'all_raw_outputs_verified': True}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['generate', 'package'])
    args = parser.parse_args()
    if args.command == 'generate':
        generate()
    else:
        package()
