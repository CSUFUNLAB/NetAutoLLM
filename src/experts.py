from data import dumps

ROLES = {
    "planner": "统筹专家",
    "collector": "数据整理专家",
    "analyst": "分析与诊断专家",
    "executor": "执行专家",
    "tester": "测试专家",
    "reviewer": "复盘专家",
}
TOOLS = {"link": ["kbps", "zero_pct", "tail_ratio", "peak_ratio", "loss_max",
                  "rtt_max", "jitter_max", "retry_max", "gap_pct", "early_end_s", "check_jitter"],
         "device": ["cpu_max", "signal_min"], "flow": ["pps_max"]}
GUIDES = {
    "planner": "依照可用数据选择采集工具，覆盖异常检测、根因定位与缓解脚本验证。",
    "collector": "对比节点与邻居，优先报告异常值。缺失不等于零，不虚构记录。",
    "analyst": "结合拓扑交叉核验，区分受影响节点和源头。单个节点提前停止传输且相邻节点仍在工作时，检查该节点应用。考虑多故障或正常状态。证据不足则低置信。",
    "executor": "生成单行 Python 缓解脚本。按策略给定的节点和限额调用 limit_udp(node, pps)，不得追加其他代码。",
    "tester": "审核实际脚本与诊断节点、流量分级、隔离范围、验收和回滚条件。任一不符都要拒绝。",
    "reviewer": "基于执行回执复盘。区分实验流量验证与原网络效果，不能声称历史设备已恢复。",
}
SCHEMA = {
    "planner": '选择输入中可用工具的非空子集。格式 {"tools":["link","flow","device"]}',
    "collector": '格式 {"summary":"精简的观测摘要","focus":[重点节点整数编号]}',
    "analyst": '分类仅限 appdown 应用崩溃、traffic 异常流量、delayloss 时延或丢包、'
               'nodedown 节点宕机、signal 弱信号、cpu 过载、firewall 配置错误。'
               '正常时 faults 和 nodes 均为空数组。异常时 nodes 按根因可能性降序列出1至3个观测节点整数编号。'
               'confidence 为0至1的数值。格式 {"faults":[],"nodes":[],"confidence":0.9}',
    "executor": '根据 policy.node 和 policy.cap_pps 生成脚本，整数参数须与策略一致。格式 {"script":"limit_udp(7, 20)","plan":"影响范围","check":"如何验收","rollback":"回退方式"}',
    "tester": '格式 {"approve":true,"feedback":"简短审核意见"}',
    "reviewer": '按主题、逻辑、覆盖、可理解性分别打0至10分。格式 {"case":"简明经验","scores":[8,8,8,8]}',
}
UNITS = ("kbps 为吞吐中位数，zero_pct 为低吞吐窗口百分比，tail_ratio 为末段与初段吞吐比，"
         "peak_ratio 为峰值与中位数比，loss_max 为丢包百分比，rtt_max 和 jitter_max 单位毫秒，"
         "retry_max 为重传数，cpu_max 和 signal_min 为百分制，pps_max 为流每秒包数峰值。"
         "early_end_s 为比各节点结束时刻中位数早停的秒数，gap_pct 为观测区间空窗百分比。"
         "check_jitter 表示抖动超过窗口长度，可能有测量问题，不能单凭它归因。")


def messages(role, payload, private=True, examples=()):
    system = "你是网络运维" + ROLES[role] + "。只返回一个合法 JSON 对象，不加代码围栏。"
    if private:
        system += GUIDES[role]
        if examples:
            system += "历史经验仅作参考：" + dumps(examples)
    if role in ("analyst", "collector"):
        system += UNITS
    return [{"role": "system", "content": system + SCHEMA[role]},
            {"role": "user", "content": dumps(payload)}]


def available(nodes):
    keys = {k for row in nodes.values() for k in row}
    return [tool for tool, fields in TOOLS.items() if keys.intersection(fields)]


def observe(evidence, tools):
    keys = {k for t in tools for k in TOOLS[t]}
    return {"nodes": {i: {k: v for k, v in d.items() if k in keys}
                      for i, d in evidence["nodes"].items()}, "edges": evidence["edges"]}


def plan_input(evidence):
    return {"task": "检查异常、定位根因、审查缓解建议",
            "available": available(evidence["nodes"]), "count": len(evidence["nodes"])}
