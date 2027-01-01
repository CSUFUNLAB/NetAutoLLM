"""Frozen-model five-way diagnosis with a baseline and four paired review conditions."""
import math
import random
from collections import Counter
from statistics import mean

from experts import ROLES
from signals import ROLES as REVIEWERS, TOOLS, streams, profile, symptoms, describe_profile

# Freeze the classification prompts independently of the mitigation workflow.
GUIDES = {
    "planner": "依照可用数据选择采集工具，覆盖异常检测、根因定位与离线缓解评审。",
    "collector": "对比节点与邻居，优先报告异常值。缺失不等于零，不虚构记录。",
}

OPTIONS = [
    ((), "正常"),
    (("appdown",), "应用崩溃"),
    (("traffic",), "异常流量"),
    (("delayloss",), "时延或丢包"),
    (("delayloss", "traffic"), "时延或丢包与异常流量并发"),
]
ANSWERS = (
    "正常运行，负载平稳，质量和连续性没有明显问题",
    "应用崩溃，特征为其他业务仍在传输而单条连接提前停止",
    "异常流量，负载升高但没有独立的持续时延或丢包现象",
    "时延或丢包，质量显著恶化，但没有数量级的流量激增",
    "并发故障，极高负载与持续时延或丢包同时存在",
)
FOCUS = ("连接连续性", "吞吐强度", "时延与丢包")
TEMPERATURE = .5
MIN_PROB = .5
SEEDS = tuple(range(10))
VIEWS = {
    "continuity": "你负责连接连续性复核。检查同一接收端是否只有一条连接持续早停，区分短暂空窗和整体收尾。",
    "load": "你负责流量复核。检查同侧链路的相对强度和首末段变化，区分短时峰值、持续偏高和数量级激增。",
    "quality": "你负责链路质量复核。检查时延和丢包的持续性，区分瞬时拥塞和持续退化，任一项都可以提供独立证据。",
}
COMMON = "你负责全局复核。独立核对连接连续性、流量和链路质量。"
TASK = "请综合全局观测选择完整场景，允许并发。缺测不代表异常，明确的单链路中断优先。"
# (specialized instructions, isolated tool results and notes)
FACTORIAL = {"A": (False, False), "B": (True, False),
             "C": (False, True), "D": (True, True)}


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


def probability(logits):
    if len(logits) != len(OPTIONS) or not all(map(math.isfinite, logits)):
        raise ValueError("Expected five finite scores")
    weights = [math.exp((x-max(logits))/TEMPERATURE) for x in logits]
    return [v/sum(weights) for v in weights]


def vote(scores, seed):
    if set(scores) != set(REVIEWERS):
        raise ValueError("Expected all three reviewer roles")
    distributions = [probability(scores[r]) for r in REVIEWERS]
    picks = [random.Random(f"{seed}/{j}").choices(range(len(p)), weights=p, k=1)[0]
             for j, p in enumerate(distributions)]
    winner, n = Counter(picks).most_common(1)[0]
    probs = [mean(x) for x in zip(*distributions)]
    failure = ("no_majority" if n < 2 else
               "low_probability" if probs[winner] < MIN_PROB else None)
    return dict(votes=picks, probabilities=probs, support=n, failure=failure,
                choice=winner if not failure else None)


def observed(v):
    return {True: "有", False: "无", None: "缺测"}[v]


def detailed(s):
    level = {"extreme": "极高，超过常态一个数量级或更高",
             "raised": "偏高，但没有达到数量级突增", "usual": "平稳", None: "缺测"}
    return (f"负载水平：{level[s['load']]}。\n持续时延上升：{observed(s['lag'])}。\n"
            f"持续丢包：{observed(s['loss'])}。\n单条连接明显提前停止：{observed(s['early'])}。")


class Review:
    def __init__(self, model, indexes, event):
        self.choose = model.choose
        self.indexes = indexes
        self.flows = streams(event["windows"])
        self.profile = event["profile"]
        if profile(self.flows) != self.profile:
            raise ValueError("Profile disagrees with ten-second windows")
        self.flags = symptoms(self.profile)
        self.strategy = self.plan(len(event["nodes"]), len(event["edges"]))
        self.focus = self.collect()
        self.findings = {r: TOOLS[r](self.flows) for r in REVIEWERS}
        self.notes = {r: self.retrieve(r, item.query) if item.measures else ""
                      for r, item in self.findings.items()}

    def retrieve(self, role, query):
        return "".join(self.indexes[role].lookup(role, query))

    def context(self, role, query, extra):
        note = self.retrieve(role, query)
        guide = GUIDES[role] if role != "analyst" else ""
        return "你是网络运维" + ROLES[role] + "。" + guide + ("参考经验：" + note if note else "") + extra

    def plan(self, nodes, edges):
        missing = None in self.profile.values()
        query = "network with incomplete measurements" if missing else "network with many nodes and multiple flows"
        system = self.context("planner", query, "优先补齐缺项。" if missing else "综合扫描可用的链路和时序。")
        coverage = "有缺项" if missing else "字段齐全"
        question = (f"核查连接连续性、吞吐和质量，诊断当前网络场景。网络有{nodes}个观测节点，{edges}条边。"
                    f"十秒窗口摘要{coverage}。选择首轮采集策略。")
        options = ("先用已有的链路摘要，分歧时重新计算窗口", "先核对原始窗口并补充链路定量证据")
        scores = self.choose("planner", system, question, options)
        return scores.index(max(scores))

    def collect(self):
        extra = "停传比较限于同一接收端。" if self.flags["early"] is not None else "无可靠停传对照。"
        system = self.context("collector", describe(self.flags), extra)
        scores = self.choose("collector", system, detailed(self.flags) + "\n哪项观测最需要分析专家复核？", FOCUS)
        return FOCUS[scores.index(max(scores))]

    def baseline(self, turn):
        extra = "有明确早停证据。" if self.flags["early"] else ""
        system = self.context("analyst", describe(self.flags), extra)
        system += "根据链路测量判断故障，明确的单链路中断优先。缺测不代表异常。"
        question = "整理专家建议复核" + self.focus + "，请独立核对全部证据。\n" + detailed(self.flags)
        if turn or self.strategy:
            question += "\n窗口复核：" + describe_profile(self.profile)
        if turn:
            question += "\n上轮结论已作废。本轮重新检查强度、连续性和质量是否分别满足条件。"
        logits = self.choose("analyst", system, question + "\n哪项与以上观测最符合？", ANSWERS)
        return dict.fromkeys(REVIEWERS, logits)

    def panel(self, mode, turn):
        angles, scoped = FACTORIAL[mode]
        sealed = {}
        for role in REVIEWERS:
            note = self.notes[role] if scoped else "".join(self.notes.values())
            system = (VIEWS[role] if angles else COMMON) + TASK
            if note:
                system += ("本岗位经验，仅供核查：" if scoped else "共享经验，仅供核查：") + note
            evidence = detailed(self.flags)
            if scoped and not turn:
                evidence += "\n专项观测：" + self.findings[role].text
            else:
                evidence += "\n核查观测：\n" + "\n".join(self.findings[r].text for r in REVIEWERS)
            if turn:
                evidence += "\n补充原始量化摘要：" + describe_profile(self.profile)
                evidence += "\n上轮意见作废。对照三项观测重新独立判断。"
            tag = "analyst_" + role if angles else "analyst_common"
            sealed[role] = self.choose(tag, system, evidence + "\n哪项与以上观测最符合？", ANSWERS)
        return sealed

    def predict(self, mode, sequence):
        rounds = {}
        for seed in SEEDS:
            for turn in range(2):
                if turn not in rounds:
                    rounds[turn] = self.baseline(turn) if mode == "v3" else self.panel(mode, turn)
                result = vote(rounds[turn], f"{seed}/{sequence}/{turn}")
                divided = mode != "v3" and len(set(result["votes"])) > 1
                if not divided and not result["failure"]:
                    break
            yield seed, result["choice"], turn + 1
