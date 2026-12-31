# NetAutoLLM

网络健康管理离线实验。使用外置 Wi-Fi V4 快照（75 组采集，10 秒窗口，场景目录弱标签）。将快照解压到 `src/work/`。原论文测试集、微调语料及权重需另备。原始采集导入工具见[旧版](https://github.com/CSUFUNLAB/NetAutoLLM/tree/69c11b9/src)。

Linux，Python 3.10，CUDA 12.4，支持 BF16 的 GPU，空闲显存至少 24 GiB。以下命令使用本地模型和新的输出目录。

```bash
cd src
python -m pip install -r requirements-gpu.txt
export CUDA_VISIBLE_DEVICES=0
export BASE=/path/to/Meta-Llama-3-8B-Instruct
export ENCODER=/path/to/all-MiniLM-L6-v2

# 冻结模型，运行 V3 和四组评审
bash panel_experiment.sh check

# 六专家诊断、溯源、离线缓解评审及经验更新
python run.py --base "$BASE" --encoder "$ENCODER" --votes 3 --online --out runs/team
```

`runs/check/comparison.json` 给出种子 0 和种子 0–9 的五分类结果，温度和置信阈值均为 0.5，拒答计错。A/B 共享工具与经验，C/D 首轮按角色隔离。A/C 统一评审，B/D 按连续性、负载和链路质量分工。

可选训练用 `python train.py --base "$BASE" --corpus examples.jsonl --out adapters --seed 42`。每行包含 `role`（见 experts.py）、`group`（提示分组）和以助手回复结尾的 `messages`。加载六个角色的 LoRA 时给 `run.py` 加 `--adapters adapters`。
