#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Select a GPU}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
p="${PYTHON:-python}"
out="runs/${1:-$(date +%Y%m%d-%H%M%S)}"
"$p" -m unittest -q
"$p" -u panel_run.py --base "${BASE:?Set BASE}" --encoder "${ENCODER:?Set ENCODER}" --factorial --out "$out"
"$p" panel_score.py --run "$out"
