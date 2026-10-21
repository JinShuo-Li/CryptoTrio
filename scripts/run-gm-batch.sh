#!/usr/bin/env bash
# Linux equivalent of run-gm-batch.ps1 for the local GM research batch.
# Usage: scripts/run-gm-batch.sh [tournament|league|both|hybrid|hybrid-compare]
# Environment: PYTHON (default: python3), MAX_NEW_TOKENS, SEED, PROMPTS.
set -euo pipefail

mechanism="${1:-both}"
max_new_tokens="${MAX_NEW_TOKENS:-512}"
seed="${SEED:-20261019}"
python_bin="${PYTHON:-python3}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
prompts="${PROMPTS:-$repo/backend/examples/gm-scale-prompts.jsonl}"

case "$mechanism" in
    tournament|league|both|hybrid|hybrid-compare) ;;
    *) printf 'Unknown mechanism: %s\n' "$mechanism" >&2; exit 2 ;;
esac

if [[ ! -f "$prompts" ]]; then
    printf 'Prompt manifest not found: %s\n' "$prompts" >&2
    exit 2
fi

mapfile -t _count < <(grep -cve '^[[:space:]]*$' "$prompts" || true)
prompt_count="${_count[0]:-0}"
case "$mechanism" in
    both) profiles=(tournament league) ;;
    hybrid-compare) profiles=(tournament hybrid) ;;
    *) profiles=("$mechanism") ;;
esac

stamp="$(date +%Y%m%d-%H%M%S-%3N)"
batch="$repo/outputs/manual-$stamp"
printf 'Model: %s\n' "$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_id"])' "$repo/models/model-lock.json")"
printf 'Python: %s\n' "$python_bin"
printf 'Plan: %s outputs; cap %s tokens; output %s\n' "$((prompt_count * 2 * ${#profiles[@]}))" "$max_new_tokens" "$batch"

mkdir -p "$batch"
cd "$repo"
for profile in "${profiles[@]}"; do
    run="$batch/$profile"
    printf 'Starting %s. Each completed sample is flushed to samples.jsonl.\n' "$profile"
    "$python_bin" -B -X utf8 -u scripts/gm_reproduce.py generate \
        --mechanism "$profile" --prompts "$prompts" --limit "$prompt_count" \
        --max-new-tokens "$max_new_tokens" --seed "$seed" --output "$run" \
        2>&1 | tee "$batch/$profile.log"
    "$python_bin" -B -X utf8 scripts/evaluate_gm_scale.py \
        --run "$run" --prompts "$prompts" 2>&1 | tee "$batch/$profile-evaluation.log"
done

if [[ "$mechanism" == "hybrid-compare" ]]; then
    "$python_bin" -B -X utf8 scripts/compare_gm_hybrid.py \
        --batch "$batch" --prompts "$prompts" 2>&1 | tee "$batch/comparison.log"
fi

printf 'Finished. Review evaluation.json under %s\n' "$batch"
