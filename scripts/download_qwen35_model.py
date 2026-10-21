"""Download a pinned official Qwen3.5-9B checkpoint; do not activate it yet."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'Qwen/Qwen3.5-9B'
REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
LOCAL = ROOT / 'models/Qwen3.5-9B'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--loading', choices=('bnb-nf4-double-bf16', 'mps-fp16'),
                        default='bnb-nf4-double-bf16',
                        help='Explicit runtime profile; MPS FP16 needs substantially more memory.')
    args = parser.parse_args()
    candidate = {'model_id': MODEL, 'revision': REVISION, 'local_path': str(LOCAL),
                 'loading': args.loading,
                 'python_environment': '.venv-mps' if args.loading == 'mps-fp16' else '.venv-qwen35',
                 'text_only': True}
    path = ROOT / 'models/qwen35-candidate.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != candidate:
        raise ValueError('Candidate configuration differs; inspect before replacing it')
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=LOCAL,
                      allow_patterns=['*.json', '*.safetensors', '*.txt', '*.md', 'LICENSE', '*.jinja'],
                      max_workers=2)
    path.write_text(json.dumps(candidate, indent=2), encoding='utf-8')
    print('Download complete. Active model has not changed.', flush=True)


if __name__ == '__main__':
    main()
