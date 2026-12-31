# NetAutoLLM

六专家离线推理、双池检索、诊断投票和缓解方案复核。将 Wi-Fi V4 的 `evidence.jsonl` 放到 `src/work/`。需要 Python 3.10、CUDA 12.4、支持 BF16 的 GPU 和本地模型。

```bash
cd src
python -m pip install -r requirements-gpu.txt
export BASE=/path/to/Meta-Llama-3-8B-Instruct
export ENCODER=/path/to/all-MiniLM-L6-v2
CUDA_VISIBLE_DEVICES=0 python run.py --base "$BASE" --encoder "$ENCODER" --votes 3 --online --out runs/team
```

默认冻结模型，`--online` 仅更新经验。可选训练执行 `python train.py --base "$BASE" --corpus examples.jsonl --out adapters --seed 42`，再给推理命令添加 `--adapters adapters` 并换一个输出目录。语料每行含 `role`、`group`、`messages`，六个角色各至少两组提示，最后一条为助手回复。

[五分类、消融与评测脚本](https://github.com/CSUFUNLAB/NetAutoLLM/tree/6dee400)
