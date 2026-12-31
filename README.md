# NetAutoLLM

NetAutoLLM 是面向网络健康管理的离线复现实验代码，涵盖链路观测处理、异常检测、故障诊断和处置建议评审。多专家实验关注两个问题，分别是评审角度分工和私有经验池对诊断结果的影响。

## 快速检查

在仓库根目录使用 Python 3.10 或更高版本。单元测试和规则基线只需要 Python 标准库。仓库不含原始采集数据、模型权重和历史运行结果。

```bash
cd reproduction
python -m unittest -q
```

以下命令均在 `reproduction/` 目录执行。

## 数据与规则基线

[prepare.py](reproduction/prepare.py) 从场景目录名解析故障和节点弱标签，将标签与观测分别写入 `work/labels.json` 和 `work/evidence.jsonl`。链路文件按 `<发送节点>_<接收节点>_<序号>.csv` 命名，也支持同名的 iPerf JSON 文件。

例如，可将下面的模拟数据保存为 `captures/data_normal_node_0_0/node_8/8_7_0.csv`，用于检查处理流程。单个模拟样本无法衡量诊断精度。

```csv
timesecs,start,end,bits_per_second,rtt,lost_percent,jitter_ms
1700000000,0,1,8000000,1700,0,0.4
1700000000,10,11,8100000,1900,0,0.5
1700000000,20,21,7900000,1800,0,0.4
```

`timesecs` 是起始时间戳（秒），`start` 和 `end` 是相对秒数，`rtt` 的单位为微秒。五分类评估支持正常、应用崩溃、异常流量、时延或丢包，以及后两类并发。对应的场景目录示例见下表。

| 场景 | 目录名示例 |
| --- | --- |
| 正常 | `data_normal_node_0_0` |
| 应用崩溃 | `data_appdown_node_8_0` |
| 异常流量 | `data_traffic_node_8_0` |
| 时延或丢包 | `data_delayloss_node_8_0` |
| 并发 | `data_delayloss_node_8_traffic_node_9_2` |

```bash
python prepare.py --data captures --out work --window 10
python link_profile.py --data work --out work/links
python symptoms.py --data work --out runs/rule-links
python run.py --engine rules --out runs/rules
```

查看 `work/audit.json` 核对有效样本数和跳过原因。链路规则预测保存在 `runs/rule-links/predictions.jsonl`，诊断流程的指标保存在 `runs/rules/metrics.json`。重复实验请使用新的输出目录，避免混用不同批次的数据。

## 多专家实验（无需微调）

三个专家分别检查连接连续性、流量负载和链路质量。[panel.py](reproduction/panel.py) 控制评审分工和信息可见范围，[panel_tools.py](reproduction/panel_tools.py) 提供测量工具，[panel_notes/](reproduction/panel_notes/) 保存各领域的检索条目。下表中的四组实验使用相同的观测与工具，改变首轮可见的信息和评审指令。

| 组别 | 评审角度 | 工具结果与检索条目 |
| --- | --- | --- |
| A | 统一 | 共享 |
| B | 分工 | 共享 |
| C | 统一 | 按角色隔离 |
| D | 分工 | 按角色隔离 |

先完成上面的数据处理和链路规则预测，再在 Linux 上准备支持 BF16 的 CUDA 环境、本地指令模型和文本编码器。将示例路径替换为本地模型目录。

```bash
python -m pip install -r requirements-gpu.txt
export PYTHON="$(command -v python)"
export BASE=/path/to/Meta-Llama-3-8B-Instruct
export ENCODER=/path/to/all-MiniLM-L6-v2
CUDA_VISIBLE_DEVICES=0 PANEL_FACTORIAL=1 bash panel_experiment.sh example
```

脚本离线加载模型，执行推理、回放校验和评分。四组对照结果见 `runs/panel-example/comparison.json`，互补证据实验结果见 `runs/evidence-example/comparison.json`。再次运行时请将 `example` 换成新的实验名。
