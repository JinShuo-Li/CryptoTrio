"""Activate only a locally validated candidate; optionally remove old weight shards."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remove-old-weights', action='store_true')
    args = parser.parse_args()
    candidate = json.loads((ROOT / 'models/qwen35-candidate.json').read_text(encoding='utf-8'))
    report = json.loads((ROOT / 'outputs/qwen35-loading-check.json').read_text(encoding='utf-8'))
    digest = hashlib.new('sm3', (ROOT / 'scripts/local_model.py').read_bytes()).hexdigest()
    if report.get('model') != candidate or report.get('loader_sm3') != digest:
        raise ValueError('Candidate or loader differs from successful validation')
    rows = report.get('samples', [])
    if len(rows) != 3 or {r['mechanism'] for r in rows} != {'plain', 'tournament', 'league'}:
        raise ValueError('Incomplete validation report')
    if any(not r['text'].strip() or (r['mechanism'] != 'plain' and r['marked_steps'] < 1) for r in rows):
        raise ValueError('Validation has empty output or missing watermark steps')
    directory = Path(candidate['local_path']).resolve()
    if directory != (ROOT / 'models/Qwen3.5-9B').resolve():
        raise ValueError('Unexpected candidate path')
    index = json.loads((directory / 'model.safetensors.index.json').read_text(encoding='utf-8'))
    for name in set(index['weight_map'].values()):
        path = (directory / name).resolve()
        if path.parent != directory or not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Missing or invalid checkpoint shard')
    active = ROOT / 'models/model-lock.json'
    backup = ROOT / 'models/model-lock-before-qwen35.json'
    old = json.loads(active.read_text(encoding='utf-8')) if active.exists() else None
    if old is not None and old != candidate and not backup.exists():
        shutil.copy2(active, backup)
    temporary = active.with_suffix('.pending.json')
    temporary.write_text(json.dumps(candidate, indent=2), encoding='utf-8')
    temporary.replace(active)
    removed = []
    if args.remove_old_weights:
        old_dir = (ROOT / 'models/Qwen3-1.7B').resolve()
        if old_dir.parent != (ROOT / 'models').resolve():
            raise ValueError('Old model directory escapes models')
        for path in old_dir.glob('*.safetensors'):
            if path.is_symlink() or path.resolve().parent != old_dir:
                raise ValueError('Unexpected linked weight file')
            size = path.stat().st_size
            path.unlink()
            removed.append({'file': path.name, 'bytes': size})
    receipt = {'active_model': candidate, 'removed_old_weights': removed,
               'experiment_data_preserved': True}
    (ROOT / 'outputs/qwen35-activation.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
