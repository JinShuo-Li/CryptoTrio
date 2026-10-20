"""Descriptive paired development comparison; deliberately no fitted threshold."""

import argparse
import json
from pathlib import Path
import statistics

from evaluate_gm_scale import separation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tournament', type=Path)
    parser.add_argument('league', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {'calibrated': False, 'accuracy_advantage_established': False,
              'limitations': ['Development prompts only; no independent threshold calibration',
                              '30 tournament layers versus one five-round comparator: unequal strength',
                              'No human quality review; raw mean-g scores across profiles are not comparable'],
              'profiles': {}}
    plain_texts = []
    metadata = []
    for name in ('tournament', 'league'):
        directory = getattr(args, name)
        meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        metadata.append(meta)
        rows = [json.loads(line) for line in (directory / 'samples.jsonl').read_text(encoding='utf-8').splitlines()]
        plain = [r for r in rows if r['mode'] == 'plain']
        marked = [r for r in rows if r['mode'] == 'watermarked']
        if len(rows) != 2 * meta['prompt_count'] or {r['id'] for r in plain} != {r['id'] for r in marked}:
            raise ValueError('Incomplete paired run')
        plain_texts.append({r['id']: r['text'] for r in plain})
        deleted = [{**r, 'text_detection': r['deletion_10pct']['detection']} for r in marked]
        result['profiles'][name] = {
            'profile': meta['profile'], 'pairs': len(marked),
            'original_separation': separation(plain, marked),
            'deleted_marked_vs_original_plain': separation(plain, deleted),
            'mean_generation_seconds': {mode: statistics.mean(r['generation_seconds'] for r in rows if r['mode'] == mode)
                                        for mode in ('plain', 'watermarked')},
            'authenticated_originals': sum(r['verification']['integrity'] == 'authenticated_match' for r in rows),
            'modified_bodies_flagged': sum(r['modified_text_verification']['integrity'] == 'modified_since_signed' for r in rows),
            'forged_metadata_rejected': sum(not r['forged_metadata_verification']['signature_valid'] for r in rows),
            'encrypted_prompts_recovered': sum(r['prompt_recovery_matches'] for r in rows),
            'token_roundtrip_failures': sum(not r['token_roundtrip_equal'] for r in rows)}
    for field in ('model', 'sampling', 'prompts_sm3', 'watermark_key_id'):
        if metadata[0][field] != metadata[1][field]:
            raise ValueError('Mismatched experiment setting: ' + field)
    result['plain_texts_identical'] = plain_texts[0] == plain_texts[1]
    if not result['plain_texts_identical']:
        raise ValueError('Paired controls differ; investigate before comparing mechanisms')
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
