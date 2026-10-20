"""Offline structural checkpoint check; imports no model or GPU libraries."""
import ast
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]


def main():
    for name in ('local_model.py', 'validate_qwen35.py', 'activate_qwen35.py', 'gm_reproduce.py'):
        ast.parse((ROOT / 'scripts' / name).read_text(encoding='utf-8'))
    directory = ROOT / 'models/Qwen3.5-9B'
    index = json.loads((directory / 'model.safetensors.index.json').read_text(encoding='utf-8'))
    total, keys = 0, set()
    for name in set(index['weight_map'].values()):
        path = (directory / name).resolve()
        if path.parent != directory.resolve():
            raise ValueError('Shard path escapes model directory')
        with path.open('rb') as stream:
            length = struct.unpack('<Q', stream.read(8))[0]
            if length > 100_000_000:
                raise ValueError('Invalid header length')
            header = json.loads(stream.read(length))
        entries = {k: v for k, v in header.items() if k != '__metadata__'}
        end = max(v['data_offsets'][1] for v in entries.values())
        if path.stat().st_size != 8 + length + end:
            raise ValueError('Truncated or malformed shard: ' + name)
        if any(index['weight_map'].get(key) != name for key in entries):
            raise ValueError('Shard tensor mapping differs from index')
        keys.update(entries)
        total += end
    if keys != set(index['weight_map']) or total != index['metadata']['total_size']:
        raise ValueError('Checkpoint tensor index mismatch')
    print(f'Syntax and shard structure OK: {total} tensor bytes. No model loaded.')
    print('This checks structure and length, not a full-file cryptographic checksum.')


if __name__ == '__main__':
    main()
