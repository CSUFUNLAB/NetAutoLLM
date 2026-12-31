from copy import deepcopy

from experts import GUIDES
from memory import Archive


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
}
TOOLS = {
    "planner": ("prioritize",), "collector": ("crosscheck_windows",),
    "analyst": ("check_interruption",)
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
    def __init__(self, role, store):
        self.role = role
        self.__store = store
        self.__scratch = {}

    def use(self, tool, data):
        if tool not in TOOLS[self.role]:
            raise PermissionError(tool)
        if tool == "prioritize":
            result = "优先补齐缺项。" if data else "综合扫描可用的链路和时序。"
        elif tool == "crosscheck_windows":
            result = "停传比较限于同一接收端。" if data.get("early") is not None else "无可靠停传对照。"
        elif tool == "check_interruption":
            result = {True: "有明确早停证据。", False: "无明确早停证据。", None: "早停缺测。"}[data]
        self.__scratch[tool] = result
        return result

    def context(self, query):
        examples = self.__store.lookup(self.role, query)
        self.__scratch["retrieved"] = examples
        return GUIDES[self.role] + "".join("参考经验：" + ex for ex in examples), len(examples)


class Library:
    """Read-only role indexes for the planner, collector and V3 analyst."""
    def __init__(self, encoder=None):
        self.encoder = Archive(encoder=encoder)
        self.stores = {}
        for role in NOTES:
            store = Archive()
            store.vector = self.encoder.vector
            store.entries = [dict(role=role, signature=k, case=v, scores=[8]*4)
                             for k, v in NOTES[role]]
            self.stores[role] = store

    def session(self, role):
        return Private(role, self.stores[role])


class Board:
    """Per-event blackboard with dependency tracking."""
    def __init__(self, source):
        self.__source = deepcopy(source)
        self.__published = {}
        self.__active = set()
        self.trace = []

    def read(self, name):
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

    def reset(self, reason, keep=("plan",)):
        self.__published = {k: v for k, v in self.__published.items() if k in keep}
        self.trace.append({"state": "reset", "reason": reason, "resume": "collect"})
