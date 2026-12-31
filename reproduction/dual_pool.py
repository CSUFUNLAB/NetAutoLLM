"""Role-local case retrieval and event-local shared state. No access to evaluation labels."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

from experts import GUIDES, ROLES
from memory import Archive
from prepare import read, save


# Authored measurement notes, never extracted from event labels or model answers.
NOTES = {
    "planner": [
        ("network with many nodes and multiple flows", "全网先核对数据覆盖和链路关系，再按异常信号逐项验证。"),
        ("network with incomplete measurements", "关键字段缺失时安排补采，不对缺失项赋零。")],
    "collector": [
        ("connection stopped early", "检查同一接收端的其他连接，避免跨设备比较时钟。"),
        ("unusually high throughput", "看高分位吞吐与常态的倍数，区分负载强度。"),
        ("persistent delay or packet loss", "持续时延上升和持续丢包分别核对，保留缺测标记。")],
    "analyst": [
        ("connection stopped early", "提前中断应有时间差证据，单凭丢包或高负载不能推断连接中断。"),
        ("raised throughput", "负载偏高与数量级上升强度不同，注意是否另有独立的质量问题。"),
        ("extremely high throughput", "检查时延和丢包中是否有任一项持续异常，高吞吐本身不证明质量恶化。"),
        ("sustained latency increase", "时延依据首尾时段的差值，不能用单点峰值代替。"),
        ("persistent packet loss", "持续丢包本身就是质量问题，即使时延没有上升也不能忽略。"),
        ("stable network measurements", "以观测为准，不从缺失记录推断故障。")],
    "executor": [
        ("unusually high throughput", "优先隔离回放可疑流量并对照吞吐变化，不改生产策略。"),
        ("persistent delay or packet loss", "先用副本验证队列与链路质量，保留原始测量。"),
        ("connection stopped early", "先核对服务状态与连接时间线，重启需要人工审批。")],
    "tester": [
        ("network with high traffic", "分别检查业务误伤风险和带宽开销。"),
        ("persistent delay or packet loss", "验收证据应覆盖受影响的时延或丢包指标。")],
    "reviewer": [
        ("network symptoms and diagnostic review", "把已观测现象、推断和仍待实测的措施分别记录。")],
}
TOOLS = {
    "planner": ("prioritize",), "collector": ("crosscheck_windows",),
    "analyst": ("check_interruption",), "executor": ("rollback_checklist",),
    "tester": ("risk_checklist",), "reviewer": ("case_rubric",),
}


def describe(flags):
    words = []
    if flags["early"]:
        words.append("connection stopped early")
    if flags["lag"]:
        words.append("sustained latency increase")
    if flags["loss"]:
        words.append("persistent packet loss")
    load = flags["load"]
    if load in ("extreme", "raised"):
        words.append("extremely high throughput" if load == "extreme" else "raised throughput")
    if None in flags.values():
        words.append("incomplete measurements")
    return " and ".join(words) or "stable network measurements"


class Private:
    """One capability is supplied to one role. No role argument on lookup or tool calls."""
    def __init__(self, role, enabled, store):
        self.role = role
        self.enabled = enabled
        self.__store = store if enabled else None
        self.__scratch = {} if enabled else None

    def use(self, tool, data):
        if not self.enabled or tool not in TOOLS[self.role]:
            raise PermissionError(tool)
        if tool == "prioritize":
            result = "优先补齐缺项。" if data else "综合扫描可用的链路和时序。"
        elif tool == "crosscheck_windows":
            result = "停传比较限于同一接收端。" if data.get("early") is not None else "无可靠停传对照。"
        elif tool == "check_interruption":
            result = {True: "有明确早停证据。", False: "无明确早停证据。", None: "早停缺测。"}[data]
        elif tool == "rollback_checklist":
            result = "限定在副本，写明验证指标和撤销试验的方法。"
        elif tool == "risk_checklist":
            result = "考虑对其他业务的影响、资源成本、缺少回退和审批的风险。"
        else:
            result = "四项独立判断，不要将未经实测的措施当成已生效。"
        self.__scratch[tool] = result
        return result

    def context(self, query):
        if not self.enabled:
            return "", 0
        examples = self.__store.lookup(self.role, query)
        self.__scratch["retrieved"] = examples
        return GUIDES[self.role] + "".join("参考经验：" + ex for ex in examples), len(examples)


class Library:
    """A read-only view for one run, with physically separate role files on disk."""
    def __init__(self, encoder=None, history=None, notes=True):
        self.encoder = Archive(encoder=encoder)
        self.stores = {}
        for role in ROLES:
            store = Archive()
            store.vector = self.encoder.vector
            if notes:
                store.entries = [dict(role=role, signature=k, case=v, scores=[8]*4)
                                 for k, v in NOTES[role]]
            if history:
                extra = read(Path(history) / (role + ".json"))
                if any(r["role"] != role for r in extra):
                    raise ValueError("Invalid private history for " + role)
                store.entries.extend(extra)
            self.stores[role] = store

    def session(self, role, enabled=True):
        return Private(role, enabled, self.stores[role])

    def commit(self, pending, folder):
        """Offline worker. Does not mutate the retrieval view or compare against authored notes."""
        folder.mkdir(parents=True, exist_ok=False, mode=0o700)
        actions = Counter()
        audit = []
        for role in ROLES:
            dest = Archive()
            dest.vector = self.encoder.vector
            for item in pending:
                if item["role"] != role:
                    continue
                scores = item["scores"]
                if len(scores) != 4 or not all(type(v) is int and 0 <= v <= 10 for v in scores):
                    raise ValueError("Four integer review scores required")
                decision = dest.update(role, item["signature"], item["case"], scores)
                actions[decision["action"]] += 1
                audit.append(dict(role=role, sequence=item["sequence"], **decision))
            path = folder / (role + ".json")
            save(path, dest.entries)
            path.chmod(0o600)
        save(folder / "decisions.json", audit)
        return dict(actions)


class Board:
    """A short-lived blackboard. The scheduler still tracks dependencies when sharing is disabled."""
    def __init__(self, source, enabled=True):
        self.enabled = enabled
        self.__source = deepcopy(source) if enabled else None
        self.__published = {}
        self.__active = set()
        self.trace = []

    def read(self, name):
        if not self.enabled:
            raise PermissionError("Shared pool disabled")
        return deepcopy(self.__source if name == "source" else self.__published[name])

    def request(self, name, graph):
        if name in self.__published:
            return deepcopy(self.__published[name])
        if name in self.__active:
            raise ValueError("Cyclic behavior tree")
        deps, action = graph[name]
        self.__active.add(name)
        try:
            args = [self.request(dep, graph) for dep in deps]
            self.trace.append({"node": name, "state": "active", "requires": list(deps)})
            value = action(*args)
            self.__published[name] = deepcopy(value)
            self.trace.append({"node": name, "state": "done"})
            return deepcopy(value)
        finally:
            self.__active.remove(name)

    def status(self):
        if not self.enabled:
            raise PermissionError("Shared pool disabled")
        return {**dict.fromkeys(self.__published, "done"), **dict.fromkeys(self.__active, "active")}

    def reset(self, reason, keep=("plan",)):
        self.__published = {k: v for k, v in self.__published.items() if k in keep}
        self.trace.append({"state": "reset", "reason": reason, "resume": "collect"})
