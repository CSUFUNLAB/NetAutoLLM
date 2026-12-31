#!/usr/bin/env bash
# Run only against a local HF checkpoint. Use distinct output paths, no weight updates.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
: "${CUDA_VISIBLE_DEVICES:?Select an available GPU before running}"
export CUDA_VISIBLE_DEVICES
p="${PYTHON:-$HOME/.conda/envs/llama_factory/bin/python}"
base="${BASE:-$HOME/NetAutoLLM-2/llama8}"
enc="${ENCODER:-$HOME/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41}"
tag="${1:-$(date +%Y%m%d-%H%M%S)}"
out="runs/panel-$tag"
evidence="runs/evidence-$tag"
test -d "$base" && test -d "$enc" || { echo "Model or encoder missing" >&2; exit 1; }
test ! -e "$out" && test ! -e "$evidence" || { echo "Use a new run name" >&2; exit 1; }
"$p" -m unittest -q
design=()
if [[ "${PANEL_FACTORIAL:-0}" == 1 ]]; then
  design+=(--factorial)
fi
"$p" -u panel_run.py --base "$base" --encoder "$enc" --out "$out" "${design[@]}"
"$p" -u panel_evidence.py --base "$base" --encoder "$enc" --out "$evidence"
"$p" panel_score.py --run "$out"
"$p" panel_evaluate.py --run "$evidence" --panel "$out"
