# NetAutoLLM

六专家网络健康管理复现代码。保留数据处理、独立 LoRA、双池、诊断投票、故障溯源、缓解执行和四组评审。数据和模型另备。

## 运行

Linux、Python 3.10、CUDA 12.4，单张支持 BF16 的 GPU，空闲显存至少 24 GiB。将 Wi-Fi V4 快照解压到 `src/work/`。也可在空目录中从原始采集生成快照，例如 `captures/data_traffic_node_7_0/node_7/7_8_0.csv`。iPerf 文件提供链路区间，节点目录中的 `*.pcap_Flow.csv` 提供流包速率。场景目录产生弱标签。

```bash
cd src
python -m pip install -r requirements-gpu.txt
export CUDA_VISIBLE_DEVICES=0
export BASE=/path/to/Meta-Llama-3-8B-Instruct
export ENCODER=/path/to/all-MiniLM-L6-v2
# 已有快照时跳过下一行
python prepare.py --data captures --out work --window 10
python run.py --base "$BASE" --encoder "$ENCODER" --votes 3 --online --out runs/team
```

每次使用新的输出目录。仅诊断加 `--diagnostic-only` 并移除 `--online`。可选训练执行 `python train.py --base "$BASE" --corpus examples.jsonl --out adapters --seed 42`，再为推理添加 `--adapters adapters`。每行含 `role`、提示分组 `group` 及以助手回复结尾的 `messages`。训练执行专家时需包含新版脚本字段。

## 故障缓解（第 4.5 节，图 12、13）

[manage](src/netautollm.py) 将流量故障的首位候选节点和实测 `pps_max` 交给[执行专家](src/mitigation.py)。按 ≤50、≤200、≤1000、>1000 包/秒分档，依次限至 100、50、20、10 包/秒。专家生成单次 `limit_udp(节点, 限额)` 调用，校验后附上固定导入代码。测试专家审核完整脚本，执行专家在隔离的 Python 子进程中运行同一份源码。缺测、无对应动作或审批失败转人工，执行或验证失败不写入经验。

[流量控制](src/traffic.py) 有三种方式。

- 默认 `loopback` 在本机临时 UDP 中继上执行，比较限流前、限流中、撤销后的实际收包数。
- `--backend netns` 在新的 Linux 用户和网络命名空间内用 iptables 限制临时回环端口，需要 unshare、ip、iptables 和内核支持。失败不会回退。
- `--backend lab --event <事件ID> --lab-target 7 9000` 会临时改变已授权实验节点的防火墙。仅适用于已建的独立命名空间 `nalab-7`、接口 `nal0` 及指定 UDP 服务。需 nsenter、iptables、相应权限和现有测试流。节点必须与诊断一致。观察约 3 秒后删除专用链，匹配条件另设 15 秒截止时间。通过与丢弃计数均大于零且撤销成功才通过验证。

脚本保存在 `scripts/`，`predictions.jsonl` 记录审核、脚本摘要和测量回执。只有 `executed_verified` 才进入复盘。这里验证分级限流及撤销，不代表图 11 的原物理网络性能已经复现。

## 复核

```bash
python -m unittest -v
# 支持 Linux 命名空间时增加内核测试
TEST_NETNS=1 python -m unittest test_mitigation.MitigationTests.test_namespace
bash panel_experiment.sh check
```

单元测试用固定专家回答，回环脚本实际执行。独立的五分类实验只做诊断，读取 V4 的 75 组采集，以种子 0 为主并汇总 0–9，拒答计错。A/B 共享首轮工具与经验，C/D 分岗隔离，A/C 统一角度，B/D 按连续性、负载和质量分工。结果见 `runs/check/comparison.json`。
