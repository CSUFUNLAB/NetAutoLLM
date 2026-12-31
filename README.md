# NetAutoLLM

网络健康管理论文的离线复现。主流程覆盖六专家协作、双池、故障诊断与溯源、处置方案评审和经验更新。代码不下发设备指令。仓库未附原始采集、论文测试集、模型或适配器。

## 运行环境

Linux，Python 3.10.4，CUDA 12.4，RTX A6000（BF16，至少 24 GiB 可用显存）。以下命令在仓库根目录开始执行。模型路径指向本地 Hugging Face 格式目录。

```bash
cd src
python -m pip install -r requirements-gpu.txt
python -m unittest -q
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export BASE=/path/to/Meta-Llama-3-8B-Instruct
export ENCODER=/path/to/all-MiniLM-L6-v2
```

## 数据与诊断

将另行提供的 Wi-Fi V4 快照（75 组，10 秒窗口）解压到空的 `work/`。若从原始采集开始，按 `captures/data_traffic_node_8_0/node_8/8_7_0.csv` 组织 iPerf CSV 或同名 JSON，依次运行 `python prepare.py --data captures --window 10` 和 `python link_profile.py`。场景目录提供弱标签。

```bash
python panel_run.py --base "$BASE" --encoder "$ENCODER" --factorial --out runs/check
python panel_score.py --run runs/check
```

也可用 `bash panel_experiment.sh check` 执行以上两步。`runs/check/comparison.json` 汇总 V3 和 A–D 四组五分类结果。A/B 共享首轮工具和经验，C/D 按角色隔离。A/C 统一评审，B/D 分别考察连续性、负载和链路质量。温度和置信阈值均为 0.5，主种子 0，均值覆盖 0–9，拒答计错。省略 `--factorial` 仅运行 V3。每次使用新输出目录。

## 六专家流程

`python run.py --base "$BASE" --encoder "$ENCODER" --votes 3 --online --out runs/team` 启用经验更新。可选 `--no-public` 或 `--no-private` 做对照，关闭私有池时移除 `--online`。

可另行用 `python train.py --base "$BASE" --corpus examples.jsonl --out adapters --seed 42` 分角色训练 LoRA，再为 `run.py` 添加 `--adapters adapters`。每行需含 `role`（见 experts.py）、`source`、`group`（提示分组）和以助手回复结尾的 `messages`。四组实验不加载 LoRA。
