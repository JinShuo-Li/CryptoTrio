"""Verify the published 18-text B corpus without model inference or secret keys."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = 'outputs/four-group-last18-20261021'
BATCHES = [
    ('outputs/four-group-B-theme4-20261021', 'run_b_theme4.py', 6),
    ('outputs/four-group-B-last12-20261021', 'run_b_last12.py', 12),
]


def digest(data):
    return hashlib.new('sm3', data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--git-index', action='store_true', help='Check staged bytes instead of working files')
    parser.add_argument('--tokenizer', type=Path, help='Optional local tokenizer directory for raw-token decode verification')
    args = parser.parse_args()

    def read(name):
        if args.git_index:
            return subprocess.check_output(['git', 'show', ':' + name], cwd=ROOT)
        return (ROOT / name).read_bytes()

    def load(name):
        return json.loads(read(name))

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True, trust_remote_code=False)
    original_bytes = read(ORIGINAL + '/last18-prompts-v4.jsonl')
    original_protocol = load(ORIGINAL + '/A-last18/protocol.json')
    require(digest(original_bytes) == original_protocol['manifest_sm3'], 'Original manifest changed')
    original_tasks = {task['id']: task for task in map(json.loads, original_bytes.splitlines())}
    normalized_sources = set()
    all_ids, themes, key_ids = set(), {}, set()
    for prefix, runner, count in BATCHES:
        protocol = load(prefix + '/protocol.json')
        require(digest(read(prefix + '/' + runner)) == protocol['runner_sm3'], 'Frozen B runner changed')
        require(digest(read(ORIGINAL + '/run_study_v4.py')) == protocol['shared_runner_sm3'], 'Shared runner changed')
        for filename, expected in protocol['source_sm3'].items():
            source = read(filename)
            if digest(source) != expected:
                # The historical fingerprints used Windows CRLF source files.
                crlf = source.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
                require(digest(crlf) == expected, 'Generation source changed: ' + filename)
                normalized_sources.add(filename)
        manifest = read(prefix + '/prompts.jsonl')
        require(digest(manifest) == protocol['manifest_sm3'], 'B prompt manifest changed')
        tasks = list(map(json.loads, manifest.splitlines()))
        summary = load(prefix + '/summary.json')
        require(summary['finished'] and summary['completed'] == count and len(tasks) == count, 'Incomplete batch')
        require(protocol['group'] == 'B' and protocol['generation_watermark']
                and not protocol['lexical_watermark'] and not protocol['length_validation']
                and protocol['attempts_per_task'] == 1 and protocol['regenerations'] == 0,
                'Unexpected B protocol')
        require(protocol['model'] == original_protocol['model']
                and protocol['sampling'] == original_protocol['sampling'], 'Model or sampling changed')
        csv_rows = list(csv.DictReader(io.StringIO(read(prefix + '/article-index.csv').decode('utf-8-sig'))))
        require(len(csv_rows) == count and len(summary['records']) == count, 'Index count mismatch')
        for task, record, csv_row in zip(tasks, summary['records'], csv_rows):
            task_id = task['id']
            require(task == original_tasks[task_id] and task_id not in all_ids, 'Changed or duplicate task')
            require(record['id'] == task_id and record == load(prefix + '/records/B_' + task_id + '.json'),
                    'Attempt metadata mismatch')
            require(record['attempt'] == 1 and record['seed'] == task['seed'], 'Retry or seed mismatch')
            require(record['prompt_sm3'] == digest(task['prompt'].encode('utf-8')), 'Prompt mismatch')
            require(record['generation_watermark'] and not record['lexical_watermark']
                    and record['watermark_marked_steps'] > 0
                    and record['watermark_profile'] == protocol['watermark_profile']
                    and record['watermark_key_id'] == protocol['watermark_key_id'], 'Watermark metadata mismatch')
            body = read(prefix + '/' + record['text_file'])
            require(digest(body) == record['text_sm3'], 'Raw TXT changed: ' + task_id)
            body.decode('utf-8')
            tokens = load(prefix + '/' + record['token_file'])
            require(len(tokens) == record['generated_tokens'] and all(type(token) is int and token >= 0 for token in tokens),
                    'Invalid raw token sequence')
            require(record['watermark_marked_steps'] + record['watermark_repeated_steps'] + min(4, len(tokens)) == len(tokens),
                    'Watermark step counts mismatch')
            if tokenizer is not None:
                decoded = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                require(decoded.encode('utf-8') == body, 'Raw token decode differs from TXT')
            for field in ('id', 'text_sm3', 'prompt_sm3', 'seed', 'watermark_key_id'):
                require(csv_row[field] == str(record[field]), 'CSV metadata mismatch')
            all_ids.add(task_id)
            themes[task['theme_id']] = themes.get(task['theme_id'], 0) + 1
        key_ids.add(protocol['watermark_key_id'])
    require(len(all_ids) == 18 and len(key_ids) == 1
            and themes == {'culture-travel': 6, 'consumer-technology': 6, 'explanation-commentary': 6},
            'Incomplete three-theme corpus or inconsistent watermark key identifiers')
    print(json.dumps({'verified': 18, 'themes': themes, 'generation_watermark': True,
                      'length_validation': False, 'raw_token_decode_checked': tokenizer is not None,
                      'source_crlf_equivalence_checked': sorted(normalized_sources),
                      'checked_git_index': args.git_index}, ensure_ascii=False))


if __name__ == '__main__':
    main()
