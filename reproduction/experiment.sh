#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
p=${PYTHON:-"$HOME/.conda/envs/llama_factory/bin/python"}
repo=${LEGACY:-"$HOME/netautollm"}
base=${BASE:-"$(cd .. && pwd)/llama8"}
qwen="$repo/llm/qwen7b/qwen/Qwen2.5-7B-Instruct"
job=${1:-check}
if [[ $# -gt 0 ]]; then shift; fi
need_gpu() {
    if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        echo 'Select a free card first: CUDA_VISIBLE_DEVICES=N bash experiment.sh ...' >&2
        exit 2
    fi
}
case "$job" in
    check) "$p" -m unittest -v ;;
    prepare)
        "$p" prepare.py --data "$repo/data" --legacy "$repo/export-lora/experts_training_data.json" "$@"
        "$p" curriculum.py
        "$p" curriculum.py --legacy "$repo/export-lora/experts_training_data.json" --out legacy ;;
    rules) "$p" run.py --engine rules "$@" ;;
    train) need_gpu; "$p" train.py --base "$base" "$@" ;;
    llama) need_gpu; "$p" run.py --engine llm --base "$base" "$@" ;;
    qwen) need_gpu; "$p" run.py --engine llm --base "$qwen" "$@" ;;
    shared) need_gpu; "$p" run.py --engine llm --base "$qwen" --shared "$repo/export-lora/qwen7b_lora" "$@" ;;
    *) echo 'Jobs: check prepare rules train llama qwen shared' >&2; exit 2 ;;
esac
