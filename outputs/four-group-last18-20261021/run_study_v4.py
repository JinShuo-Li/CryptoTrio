"""Offline, resumable generation with length-only eligibility and an audit trail."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'backend')]
import research_runtime

LENGTHS = {
    'short': {'min_han': 450, 'max_han': 650, 'target': 550,
              'paragraphs': 4, 'per_paragraph': 110, 'min_new_tokens': 0, 'max_new_tokens': 1100},
    'medium': {'min_han': 1350, 'max_han': 1700, 'target': 1500,
               'paragraphs': 12, 'per_paragraph': 110, 'min_new_tokens': 0, 'max_new_tokens': 3000},
    'long': {'min_han': 2500, 'max_han': 3000, 'target': 2750,
             'paragraphs': 16, 'per_paragraph': 110, 'min_new_tokens': 0, 'max_new_tokens': 5500},
}

TOPICS = [
    (4, 'culture-travel', '文化旅行', [
        ('old-street', '城市老街的一日步行', '游记',
         '以一座不具名城市的老街为场景，按一天步行的进程写沿途街巷、店铺、生活细节和自己的观察感受。将文化观察融入具体经历，避免空泛赞美；不要给真实城市、商铺或建筑编造历史、统计数字和权威结论。'),
        ('local-museum', '地方博物馆参观随记', '参观随记',
         '以一座不具名的地方博物馆为场景，写一次参观的过程，联系展品、陈列方式和日常生活展开文化观察与个人思考。不编造真实场馆的藏品编号、馆藏数量、年代鉴定、人物引语或统计数据；对于不确定的历史解释保留分寸。'),
    ]),
    (5, 'consumer-technology', '消费科技', [
        ('headphone-choice', '耳机选购中的取舍', '经验说明',
         '围绕一个普通使用者的耳机选购过程，结合通勤、学习或居家等实际场景，具体讨论佩戴、声音、降噪、续航、连接和预算之间的取舍，并给出有条件的选择结论。可以使用常见技术名词，不涉及密码学；不编造具体品牌型号的参数、价格和测试结果。'),
        ('smart-home', '智能家居的实际使用体验', '使用随记',
         '写一个普通家庭使用智能家居的具体体验，结合照明、插座或清洁设备等日常情境，呈现便利、误触发、家人习惯、联网依赖和维护成本，并说明怎样调整使用方式。可以使用常见技术名词，不涉及密码学；不编造具体品牌产品的参数、价格和测试结果。'),
    ]),
    (6, 'explanation-commentary', '说明或评论', [
        ('community-library', '社区图书借阅制度说明', '制度说明',
         '为一个假设的社区图书角撰写便于居民理解的借阅制度说明，交代登记借还、合理借期、续借预约、图书保管、异常处理、特殊需要和反馈改进，并解释主要规则的理由。规则应连贯、可执行、兼顾公平与便利；明确这是社区图书角的方案，不冒充任何真实机构的现行规定。'),
        ('quiet-public-spaces', '对公共场所安静规则的评论', '议论评论',
         '围绕公共场所安静规则展开评论，结合图书馆、公共交通或候诊区等具体情境，讨论他人休息与必要交流之间的边界、执行方式和特殊需要。提出明确观点，以具体例子和因果分析支持论证，并给出合乎情理的改进建议；不编造真实法规条文、调查数据或名人引语。'),
    ]),
]


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.new('sm3', data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def make_prompt(title, requirements, length):
    spec = LENGTHS[length]
    return (
        f'请用自然、通顺的中文写一篇完整文章，写作题目是《{title}》。\n'
        f'内容要求：{requirements}\n'
        f'长度要求：正文必须有{spec["min_han"]}至{spec["max_han"]}个汉字，'
        f'目标约{spec["target"]}个汉字。标点、数字、英文字母、空格和换行不计入汉字数。'
        f'请预先安排全文，正文写成{spec["paragraphs"]}个自然段，每段约{spec["per_paragraph"]}个汉字。'
        '每段写四个完整句子，每句约二十五至三十个汉字；不要用只有一句话的短段落代替。'
        '通过具体动作、场景、对话或论证展开内容。各段依次推进，不重复段落；先充分展开再收束，'
        '在全文达到目标长度前不要提前总结或写结尾，避免重复凑字。\n'
        '只输出文章正文，不输出标题、小标题、编号、列表、提纲、字数声明、写作说明或思考过程。'
        '段落之间可以空一行。文章应有完整开头、展开与结尾，不要在中途停止。'
    )


def task_manifest(development=False):
    rows = []
    if development:
        for index, length in enumerate(LENGTHS):
            rows.append({
                'id': f'dev-photos-{length}', 'split': 'development',
                'family': 'organizing-family-photographs', 'theme': 'development',
                'title': '一次整理家庭旧照片的经历', 'genre': '生活随记',
                'length': length, **LENGTHS[length], 'seed': 20261121 + index,
                'prompt': make_prompt('一次整理家庭旧照片的经历',
                    '描写一次整理家庭旧照片的具体经历，交代整理缘由、分类过程、与家人的交流以及整理后的体会，以普通家庭生活为背景，不引用名人、真实公共事件或统计数据。', length),
            })
        return rows
    for theme_number, theme_id, theme_name, topics in TOPICS:
        for question_index, (family, title, genre, requirements) in enumerate(topics):
            for length_index, length in enumerate(LENGTHS):
                global_index = (theme_number - 1) * 6 + question_index * 3 + length_index
                rows.append({
                    'id': f't{theme_number:02d}-q{question_index + 1:02d}-{length}',
                    'global_index': global_index, 'split': 'evaluation',
                    'family': family, 'theme_id': theme_id, 'theme': theme_name,
                    'title': title, 'genre': genre, 'length': length,
                    **LENGTHS[length], 'seed': 20261021 + global_index,
                    'prompt': make_prompt(title, requirements, length),
                })
    return rows


def is_han(character):
    code = ord(character)
    return (0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x2FA1F
            or 0x30000 <= code <= 0x3347F)


def text_metrics(text, tokenizer):
    return {
        'han_characters': sum(is_han(c) for c in text),
        'total_characters': len(text),
        'digits': sum(c.isdecimal() for c in text),
        'sentences': len(re.findall(r'[。！？!?]+[”’\"\']*', text)),
        'paragraphs': len([p for p in re.split(r'\n\s*\n|\n', text) if p.strip()]),
        'qwen_tokens': len(tokenizer.encode(text, add_special_tokens=False)),
    }


def eligibility(text, metrics, task, stopped):
    reasons = []
    if not task['min_han'] <= metrics['han_characters'] <= task['max_han']:
        reasons.append('han_length_outside_frozen_interval')
    if not stopped:
        reasons.append('token_budget_exhausted_without_eos')
    if not re.search(r'[。！？!?][”’\"\']*\s*$', text):
        reasons.append('no_complete_final_sentence')
    if '<think>' in text or '</think>' in text:
        reasons.append('thinking_markup_in_body')
    if re.search(r'(?m)^\s*(?:#{1,6}\s|[-*]\s|\d+[.、．]\s*)', text):
        reasons.append('heading_or_list_in_body')
    if re.search(r'(?m)^\s*(?:正文[：:]|[（(]?(?:全文|正文|本文)?(?:共|约)?\d+字)', text):
        reasons.append('generation_metadata_in_body')
    if text.strip().splitlines()[0].strip('《》 \t') == task['title']:
        reasons.append('title_in_body')
    return reasons


def install_cpu_lookup(model):
    """Keep exact BF16 lookup on CPU instead of transferring its full table per token."""
    import torch
    from torch import nn
    from torch.nn import functional
    from local_model import _module_tensor
    embedding = model.get_input_embeddings()
    weight = _module_tensor(embedding, 'weight')
    if weight is None or weight.is_meta or weight.device.type != 'cpu':
        raise RuntimeError('Expected materialized CPU embedding backing')
    probes = torch.tensor([0, 1, 233, weight.shape[0] // 2, weight.shape[0] - 1])
    cpu_values = functional.embedding(probes, weight)
    gpu_values = functional.embedding(probes.to('cuda'), weight.to('cuda')).cpu()
    if not torch.equal(cpu_values, gpu_values):
        raise RuntimeError('CPU/CUDA lookup parity check failed')
    del gpu_values

    class CPULookup(nn.Module):
        def __init__(self, backing):
            super().__init__()
            self.weight = nn.Parameter(backing, requires_grad=False)

        def forward(self, input_ids):
            return functional.embedding(input_ids.cpu(), self.weight).to(input_ids.device)

    model.set_input_embeddings(CPULookup(weight))
    torch.cuda.empty_cache()
    return {'placement': 'cpu_exact_lookup_copy_activations_to_cuda',
            'weight_dtype': str(weight.dtype), 'parity_probes': probes.tolist(),
            'parity_equal': True}


def generate(args):
    import torch
    import transformers
    from transformers import LogitsProcessorList, StoppingCriteria, StoppingCriteriaList, set_seed
    from app.services.synthid.hybrid import HybridProcessor, PROFILE
    from app.services.synthid.gm import watermark_key_id
    from local_model import load_local_model, chat_template_options, synchronize, device_name

    manifest_bytes = args.manifest.read_bytes()
    tasks = [json.loads(line) for line in manifest_bytes.decode('utf-8').splitlines() if line.strip()]
    if len({t['id'] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate task IDs')
    if args.group not in {'A', 'B'}:
        raise ValueError('Generation accepts only A or B; derive C and D from eligible originals')
    key = bytes(32)
    if args.group == 'B':
        key = bytes.fromhex(json.loads((ROOT / 'private/gm-identity.json').read_text(encoding='utf-8'))['watermark_key'])
    lock = json.loads((ROOT / 'models/model-lock.json').read_text(encoding='utf-8'))
    portable_lock = {k: lock.get(k) for k in ('model_id', 'revision', 'loading', 'text_only')}
    source_names = ['scripts/local_model.py', 'scripts/research_runtime.py',
                    'backend/app/services/synthid/gm.py', 'backend/app/services/synthid/hybrid.py',
                    'backend/app/services/synthid/league.py']
    protocol = {
        'schema': 'four-group-length-qualified-generation-v4',
        'model': portable_lock, 'group': args.group,
        'watermark_profile': PROFILE if args.group == 'B' else None,
        'watermark_key_id': watermark_key_id(key) if args.group == 'B' else None,
        'manifest_sm3': digest(manifest_bytes), 'runner_sm3': digest(Path(__file__).read_bytes()),
        'source_sm3': {p: digest((ROOT / p).read_bytes()) for p in source_names},
        'tokenizer_sm3': digest((Path(lock['local_path']) / 'tokenizer.json').read_bytes()),
        'sampling': {'temperature': 0.8, 'top_k': 40, 'top_p': 0.95,
                     'repetition_penalty': 1.0, 'do_sample': True, 'thinking': False},
        'max_attempts': args.max_attempts,
        'retry_rule': 'Same prompt/budget; seed = task.seed + (attempt - 1) * 100000; first eligible attempt',
        'selection': 'Length, complete ending and format only; no detection scores; topic review follows',
        'text_transformation': 'None; one generate call per attempt; decode skip_special_tokens=True only; no continuation/truncation/editing',
        'length_budget': 'Frozen maximum output tokens per task; no minimum token/EOS suppression; actual Han count checked after natural EOS',
        'pairing_status': args.pairing_status,
        'cpu_lookup': True,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / 'protocol.json'
    if protocol_file.exists():
        if json.loads(protocol_file.read_text(encoding='utf-8')) != protocol:
            raise RuntimeError('Frozen protocol differs; use a new directory')
    else:
        write_json(protocol_file, protocol)
        (args.output / 'prompts.jsonl').write_bytes(manifest_bytes)
    (args.output / 'attempts').mkdir(exist_ok=True)
    (args.output / 'texts').mkdir(exist_ok=True)
    print(f'Loading offline model for group {args.group}; tasks={len(tasks)}', flush=True)
    tokenizer, model, device = load_local_model(lock)
    if device != 'cuda':
        raise RuntimeError('This frozen run expects CUDA NF4/BF16')
    lookup = install_cpu_lookup(model)
    write_json(args.output / 'runtime.json', {
        'started_utc': utcnow(), 'python': sys.version, 'torch': torch.__version__,
        'transformers': transformers.__version__, 'device': device, 'gpu': device_name(device),
        'embedding': lookup,
    })
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    journal = args.output / 'progress.json'
    completed = []
    for task_index, task in enumerate(tasks):
        rendered = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': task['prompt']}], tokenize=False,
            add_generation_prompt=True, **chat_template_options(lock['model_id']))
        inputs = tokenizer(rendered, return_tensors='pt').to(device)
        prefix = f'{args.group}_{task["id"]}'
        for attempt in range(1, args.max_attempts + 1):
            stem = f'{prefix}_attempt-{attempt:02d}'
            record_path = args.output / 'attempts' / f'{stem}.json'
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding='utf-8'))
                if record['eligible']:
                    completed.append(record)
                    break
                continue
            body_path = args.output / 'attempts' / f'{stem}.txt'
            token_path = args.output / 'attempts' / f'{stem}.tokens.json'
            if body_path.exists() or token_path.exists():
                raise RuntimeError(f'Incomplete prior attempt needs inspection: {stem}')
            seed = task['seed'] + (attempt - 1) * 100000
            set_seed(seed)
            processor = HybridProcessor(key, inputs.input_ids.shape[1], enabled=args.group == 'B',
                                        temperature=0.8, top_k=40, top_p=0.95)
            started = time.perf_counter()
            last_heartbeat = [started]

            class Heartbeat(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    now = time.perf_counter()
                    if now - last_heartbeat[0] >= 30:
                        write_json(journal, {'utc': utcnow(), 'task': task['id'],
                                   'group': args.group, 'attempt': attempt,
                                   'generated_tokens': input_ids.shape[1] - inputs.input_ids.shape[1],
                                   'elapsed_seconds': round(now - started, 2),
                                   'eligible_completed': len(completed), 'planned': len(tasks)})
                        last_heartbeat[0] = now
                    return False

            write_json(journal, {'utc': utcnow(), 'task': task['id'], 'group': args.group,
                       'attempt': attempt, 'eligible_completed': len(completed), 'planned': len(tasks)})
            print(f'START {prefix} attempt={attempt} seed={seed}', flush=True)
            with torch.inference_mode():
                output = model.generate(
                    **inputs, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                    repetition_penalty=1.0, min_new_tokens=task.get('min_new_tokens', 0),
                    max_new_tokens=task['max_new_tokens'],
                    pad_token_id=tokenizer.pad_token_id, use_cache=True,
                    logits_processor=LogitsProcessorList([processor]),
                    stopping_criteria=StoppingCriteriaList([Heartbeat()]))
            synchronize(device)
            elapsed = time.perf_counter() - started
            raw_ids = output[0, inputs.input_ids.shape[1]:].tolist()
            text = tokenizer.decode(raw_ids, skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
            metrics = text_metrics(text, tokenizer)
            reasons = eligibility(text, metrics, task, bool(raw_ids and raw_ids[-1] in eos))
            body_path.write_text(text, encoding='utf-8', newline='')
            write_json(token_path, raw_ids)
            record = {
                'id': task['id'], 'family': task['family'], 'theme': task['theme'],
                'title': task['title'], 'length': task['length'], 'group': args.group,
                'attempt': attempt, 'seed': seed, 'prompt_sm3': digest(task['prompt'].encode('utf-8')),
                'generated_tokens': len(raw_ids), 'metrics': metrics,
                'generation_seconds': round(elapsed, 3), 'ended_with_eos': bool(raw_ids and raw_ids[-1] in eos),
                'text_sm3': digest(text.encode('utf-8')), 'eligible': not reasons,
                'failure_reasons': reasons, 'topic_and_quality_review': 'pending',
                'attempt_text_file': f'attempts/{stem}.txt',
                'final_text_file': f'texts/{prefix}.txt' if not reasons else None,
                'recorded_utc': utcnow(),
            }
            if not reasons:
                final_path = args.output / record['final_text_file']
                if final_path.exists():
                    raise FileExistsError(f'Final text already exists: {final_path}')
                final_path.write_bytes(body_path.read_bytes())
            write_json(record_path, record)
            print(f'END {prefix} attempt={attempt} han={metrics["han_characters"]} '
                  f'tokens={len(raw_ids)} seconds={elapsed:.1f} eligible={not reasons} reasons={reasons}', flush=True)
            if not reasons:
                completed.append(record)
                break
        write_json(args.output / 'summary.json', {
            'updated_utc': utcnow(), 'planned': len(tasks), 'processed': task_index + 1,
            'eligible_completed': len(completed), 'records': completed,
            'failed_task_ids': [t['id'] for t in tasks[:task_index + 1]
                                if t['id'] not in {r['id'] for r in completed}],
            'finished': task_index == len(tasks) - 1,
            'detection_scores_used': False,
        })
    print(f'FINISHED eligible={len(completed)}/{len(tasks)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'generate'])
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--group', choices=['A', 'B'], default='A')
    parser.add_argument('--max-attempts', type=int, default=4)
    parser.add_argument('--pairing-status', default='not_verified_against_other_computer')
    args = parser.parse_args()
    if args.command == 'prepare':
        rows = task_manifest(args.development)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open('x', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps({'manifest': str(args.manifest), 'tasks': len(rows)}, ensure_ascii=False))
    else:
        if not 1 <= args.max_attempts <= 4:
            raise ValueError('Use one initial attempt and at most three regenerations')
        generate(args)


if __name__ == '__main__':
    main()
