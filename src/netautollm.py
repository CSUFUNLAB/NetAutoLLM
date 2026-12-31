"""Six-expert offline network management. Only observations reach the experts."""
import json
import math
from collections import Counter
from statistics import mean

FAULTS = {"appdown", "traffic", "delayloss", "nodedown", "signal", "cpu", "firewall"}


def dumps(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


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
    "planner": "依照可用数据选择采集工具，覆盖异常检测、根因定位与离线缓解评审。",
    "collector": "对比节点与邻居，优先报告异常值。缺失不等于零，不虚构记录。",
    "analyst": "结合拓扑交叉核验，区分受影响节点和源头。单个节点提前停止传输且相邻节点仍在工作时，检查该节点应用。考虑多故障或正常状态。证据不足则低置信。",
    "executor": "只提出可回滚的离线缓解建议，描述影响范围与验收指标，禁止提供系统命令。",
    "tester": "独立审查范围、可逆性、可行性、成本与风险。不安全就要求修正。",
    "reviewer": "概括症状、诊断路径和待验证措施。不得把拟议效果说成已发生。",
}
SCHEMA = {
    "planner": '选择输入中可用工具的非空子集。格式 {"tools":["link","flow","device"]}',
    "collector": '格式 {"summary":"精简的观测摘要","focus":[重点节点整数编号]}',
    "analyst": '分类仅限 appdown 应用崩溃、traffic 异常流量、delayloss 时延或丢包、'
               'nodedown 节点宕机、signal 弱信号、cpu 过载、firewall 配置错误。'
               '正常时 faults 和 nodes 均为空数组。异常时 nodes 按根因可能性降序列出1至3个观测节点整数编号。'
               'confidence 为0至1的数值。格式 {"faults":[],"nodes":[],"confidence":0.9}',
    "executor": '格式 {"plan":"离线建议","check":"如何验收","rollback":"回退方式"}',
    "tester": '格式 {"approve":true,"feedback":"简短审核意见"}',
    "reviewer": '按主题、逻辑、覆盖、可理解性分别打0至10分。格式 {"case":"简明经验","scores":[8,8,8,8]}',
}
UNITS = ("kbps 为吞吐中位数，zero_pct 为低吞吐窗口百分比，tail_ratio 为末段与初段吞吐比，"
         "peak_ratio 为峰值与中位数比，loss_max 为丢包百分比，rtt_max 和 jitter_max 单位毫秒，"
         "retry_max 为重传数，cpu_max 和 signal_min 为百分制，pps_max 为流每秒包数峰值。"
         "early_end_s 为比各节点结束时刻中位数早停的秒数，gap_pct 为观测区间空窗百分比。"
         "check_jitter 表示抖动超过窗口长度，可能有测量问题，不能单凭它归因。")


def messages(role, payload, examples=()):
    system = "你是网络运维" + ROLES[role] + "。只返回一个合法 JSON 对象，不加代码围栏。"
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


def signature(evidence):
    """Describe measured symptoms, omitting capture identity, node IDs and predictions."""
    groups = []
    for row in evidence["nodes"].values():
        for k, value in row.items():
            bucket = int(math.log2(1 + max(0, value)))
            groups.append(f"{k}={bucket}")
    return " ".join(sorted(groups))


class Archive:
    def __init__(self, encoder=None):
        self.entries = []
        self.cache = {}
        self.encoder = encoder
        if encoder:
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
            self.model = AutoModel.from_pretrained(encoder, local_files_only=True, use_safetensors=True).eval()

    def vector(self, text):
        if text not in self.cache:
            if self.encoder:
                import torch
                inp = self.tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
                with torch.inference_mode():
                    x = self.model(**inp).last_hidden_state.mean(1)[0]
                    self.cache[text] = dict(enumerate(x.tolist()))
            else:
                self.cache[text] = dict(Counter(text.split()))
        return self.cache[text]

    def nearest(self, role, key):
        x = self.vector(key)
        def norm(a):
            return math.sqrt(sum(v*v for v in a.values()))
        def cosine(y):
            return sum(v*y.get(t, 0.) for t, v in x.items()) / (norm(x)*norm(y) or 1)
        return max(((cosine(self.vector(e["signature"])), i) for i, e in enumerate(self.entries)
                    if e["role"] == role), default=(0., None))

    def lookup(self, role, key):
        if not self.entries:
            return []
        sim, idx = self.nearest(role, key)
        return [self.entries[idx]["case"]] if idx is not None and sim >= .3 else []

    def update(self, role, key, case, scores):
        sim, idx = self.nearest(role, key)
        item = {"role": role, "signature": key, "case": case, "scores": scores}
        action = "keep"
        if sim < .3:
            self.entries.append(item)
            action = "append"
        elif idx is not None and sim > .8 and sum(scores) > sum(self.entries[idx]["scores"]):
            self.entries[idx] = item
            action = "replace"
        return {"similarity": round(sim, 4), "action": action}


def valid_nodes(items, ids):
    return isinstance(items, list) and all(type(i) is int and i in ids for i in items) \
        and len(set(items)) == len(items)


def vote(answers, ids, threshold=.5):
    if not answers or len(answers) % 2 == 0:
        raise ValueError("Choose a positive odd number of voters")
    groups = Counter()
    good = []
    for item in answers:
        if not isinstance(item, dict):
            continue
        kinds, nodes, confidence = (item.get(k) for k in ("faults", "nodes", "confidence"))
        if not (isinstance(kinds, list) and all(isinstance(x, str) and x in FAULTS for x in kinds)
                and len(kinds) == len(set(kinds)) and valid_nodes(nodes, ids)
                and bool(kinds) == bool(nodes) and len(nodes) <= 3
                and type(confidence) in (int, float) and threshold <= confidence <= 1):
            continue
        key = tuple(sorted(kinds))
        groups[key] += 1
        good.append((key, nodes, confidence))
    if not groups or max(groups.values()) <= len(answers)//2:
        return None
    winner, n = groups.most_common(1)[0]
    ranks, conf = Counter(), []
    for kinds, nodes, value in good:
        if kinds == winner:
            conf.append(value)
            for rank, node in enumerate(nodes, 1):
                ranks[node] += 1 / rank
    return {"faults": list(winner), "nodes": sorted(ranks, key=lambda i: (-ranks[i], i))[:3],
            "confidence": round(mean(conf), 4), "support": n}


def valid_strings(obj, fields):
    return all(isinstance(obj.get(k), str) and obj[k].strip() for k in fields)


def manage(event, model, memory, *, votes=3, online=False):
    """One event shares observations and reports. Only reviewed cases persist."""
    observation = {"nodes": event["nodes"], "edges": event["edges"]}
    ids = set(map(int, observation["nodes"]))
    key = signature(observation)

    def ask(role, payload):
        cases = memory.lookup(role, key)
        chat = messages(role, payload, cases)
        if role == "analyst":
            return model.ask(role, chat, votes)
        return model.ask(role, chat, 1)[0]

    task = plan_input(observation)
    tools = ask("planner", task).get("tools")
    if not (isinstance(tools, list) and tools and all(t in task["available"] for t in tools)):
        tools = task["available"]

    result = dict(id=event["id"], status="abstain", faults=[], nodes=[], mitigation="not_started")
    for selected in (tools, task["available"]):
        public = observe(observation, selected)
        report = ask("collector", public)
        if valid_strings(report, ["summary"]) and valid_nodes(report.get("focus"), ids):
            report = dict(summary=report["summary"][:600], focus=report["focus"])
        else:
            report = dict(summary="", focus=[])
        public["report"] = report
        diagnosis = vote(ask("analyst", public), ids)
        if diagnosis:
            break
    else:
        return result

    result.update(diagnosis, status="ok", report=report)
    if not diagnosis["faults"]:
        result["mitigation"] = "not_required"
        return result

    # A proposed change remains offline and must include a test and rollback.
    public = {"diagnosis": {k: diagnosis[k] for k in ("faults", "nodes", "confidence")},
              "report": report}
    fields = ("plan", "check", "rollback")
    feedback = {}
    for _ in range(2):
        candidate = ask("executor", {**public, **feedback})
        if not valid_strings(candidate, fields):
            feedback = {"feedback": "请补全范围、验收和回退方式"}
            continue
        proposal = {k: candidate[k][:700] for k in fields}
        check = ask("tester", {**public, "proposal": proposal})
        if check.get("approve") is True and valid_strings(check, ["feedback"]):
            break
        feedback = {"feedback": str(check.get("feedback", "重新评估风险"))[:400]}
    else:
        result["mitigation"] = "manual_review"
        return result

    result.update(mitigation="reviewed_offline", proposal=proposal)
    review = ask("reviewer", {**public, "proposal": proposal, "approved": True})
    scores = review.get("scores")
    if (online and valid_strings(review, ["case"]) and isinstance(scores, list)
            and len(scores) == 4 and all(type(v) in (int, float) and 0 <= v <= 10 for v in scores)):
        result["memory"] = memory.update("analyst", key, review["case"][:500], scores)
    return result
