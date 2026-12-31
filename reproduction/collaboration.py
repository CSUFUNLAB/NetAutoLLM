"""Offline behavior tree for the five observed scenarios. No training or device actions."""
import gzip
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from closed_set import BALANCED, OPTIONS
from diagnose_links import describe_profile
from dual_pool import Board, describe
from experts import ROLES
from frozen_roles import choices
from link_profile import aggregate, describe as profile_of
from prepare import read, rows
from symptoms import symptoms

ANSWERS = [
    "正常运行，负载平稳，质量和连续性没有明显问题",
    "应用崩溃，特征为其他业务仍在传输而单条连接提前停止",
    "异常流量，负载升高但没有独立的持续时延或丢包现象",
    "时延或丢包，质量显著恶化，但没有数量级的流量激增",
    "并发故障，极高负载与持续时延或丢包同时存在",
]
FOCUS = ["连接连续性", "吞吐强度", "时延与丢包"]
TEMPERATURE = .5
MIN_PROB = .5
SEEDS = tuple(range(10))


@dataclass(frozen=True)
class Mode:
    public: bool = True
    private: bool = True
    voters: int = 3
    greedy: bool = False
    rounds: int = 2


MODES = {"full": Mode(), "no_public": Mode(public=False), "no_private": Mode(private=False),
         "single": Mode(voters=1), "greedy": Mode(voters=1, greedy=True, rounds=1),
         "no_retry": Mode(rounds=1)}


def dataset(data):
    settings = read(data / "links/source.json")
    src = data / "links/profiles.jsonl"
    if settings["window_s"] != 10 or hashlib.sha256(src.read_bytes()).hexdigest() != settings["profiles_sha256"]:
        raise ValueError("Unverified ten-second profiles")
    records = list(rows(src))
    evidence = list(rows(data / "evidence.jsonl"))
    ids = [r["id"] for r in records]
    ev = {e["id"]: e for e in evidence}
    if len(ids) != len(set(ids)) or len(evidence) != len(ids) or set(ids) != set(ev) or len(ids) != settings["events"]:
        raise ValueError("Inconsistent event IDs")
    windows = defaultdict(list)
    digest = hashlib.sha256()
    path = data / "windows.jsonl.gz"
    with (gzip.open(path, "rb") if path.exists() else open(data / "windows.jsonl", "rb")) as f:
        for line in f:
            digest.update(line)
            ident, *record = json.loads(line)
            windows[ident].append(record)
    if digest.hexdigest() != settings["windows_sha256"] or set(windows) != set(ids):
        raise ValueError("Raw windows mismatch")
    for record in records:
        ident = record["id"]
        links = aggregate(windows[ident])
        if profile_of(links) != record["profile"]:
            raise ValueError("Inconsistent link aggregate")
        # Immutable bytes keep the public source cheap to copy between task instances.
        record["source"] = {"task": "核查连接连续性、吞吐和质量，诊断当前网络场景",
                            "profile": record.pop("profile"),
                            "nodes": ev[ident]["nodes"], "edges": ev[ident]["edges"],
                            "windows": json.dumps(windows.pop(ident)).encode()}
    return records, settings


def majority(logits, voters, seed, greedy=False):
    if voters <= 0 or voters % 2 == 0 or (greedy and voters != 1):
        raise ValueError("Expected odd number of voters, one for greedy")
    weights = [math.exp((v - max(logits))/TEMPERATURE) for v in logits]
    probs = [v / sum(weights) for v in weights]
    if greedy:
        picks = [logits.index(max(logits))]
    else:
        # Separate streams with common random numbers for paired ablations.
        picks = [random.Random(f"{seed}/{j}").choices(range(len(probs)), weights, k=1)[0]
                 for j in range(voters)]
    winner, n = Counter(picks).most_common(1)[0]
    failure = None
    if n <= voters//2:
        failure = "no_majority"
    elif not greedy and probs[winner] < MIN_PROB:
        failure = "low_probability"
    return dict(votes=picks, probabilities=probs, support=n, failure=failure,
                choice=None if failure else winner)


def observed(v):
    return {True: "有", False: "无", None: "缺测"}[v]


def detailed(s):
    level = {"extreme": "极高，超过常态一个数量级或更高",
             "raised": "偏高，但没有达到数量级突增", "usual": "平稳", None: "缺测"}
    return (f"负载水平：{level[s['load']]}。\n持续时延上升：{observed(s['lag'])}。\n"
            f"持续丢包：{observed(s['loss'])}。\n单条连接明显提前停止：{observed(s['early'])}。")


def handoff(s):
    load = None if s["load"] is None else s["load"] != "usual"
    quality = True if s["lag"] or s["loss"] else None if None in (s["lag"], s["loss"]) else False
    return f"负载升高：{observed(load)}。持续质量问题：{observed(quality)}。连接早停：{observed(s['early'])}。"


class Team:
    def __init__(self, engine, library, mode, record, sequence):
        self.model = engine
        self.mode = mode
        self.sequence = sequence
        self.record = record
        self.board = Board(record["source"], mode.public)
        self.private = {name: library.session(name, mode.private) for name in ROLES}
        self.calls = []
        self.reports = {}

    def context(self, role, key, tool, arg):
        view = self.private[role]
        guide, count = view.context(key)
        extra = view.use(tool, arg) if view.enabled else ""
        return "你是网络运维" + ROLES[role] + "。" + guide + extra, count

    def select(self, role, ctx, question, answers, orders=None):
        system, count = ctx
        scores, k = choices(self.model, role, system, question, answers, orders)
        self.calls.append({"role": role, "call": k, "retrieved": count})
        return scores

    def plan(self):
        src = self.board.read("source") if self.mode.public else self.record["source"]
        missing = None in src["profile"].values()
        query = "network with incomplete measurements" if missing else "network with many nodes and multiple flows"
        ctx = self.context("planner", query, "prioritize", missing)
        coverage = "有缺项" if missing else "字段齐全"
        q = (src["task"] + f"。网络有{len(src['nodes'])}个观测节点，{len(src['edges'])}条边。"
             f"十秒窗口摘要{coverage}。选择首轮采集策略。")
        options = ["先用已有的链路摘要，分歧时重新计算窗口", "先核对原始窗口并补充链路定量证据"]
        scores = self.select("planner", ctx, q, options)
        return {"strategy": scores.index(max(scores))}

    def collect(self, plan, turn):
        src = self.board.read("source") if self.mode.public else self.record["source"]
        scan = bool(turn or plan["strategy"])
        if scan:
            links = aggregate(json.loads(src["windows"]))
            p = profile_of(links)
            if p != src["profile"]:
                raise ValueError("Recapture does not match source")
        else:
            p = src["profile"]
        flags = symptoms(p)
        ctx = self.context("collector", describe(flags), "crosscheck_windows", flags)
        question = detailed(flags) + "\n哪项观测最需要分析专家复核？"
        scores = self.select("collector", ctx, question, FOCUS)
        first = scores.index(max(scores))
        brief = {"summary": handoff(flags), "early": flags["early"], "focus": FOCUS[first],
                 "window_check": scan}
        if self.mode.public:
            brief["flags"] = flags
        return brief

    def analyze(self, report, turn):
        # This role gets only the handoff when public memory is disabled.
        if self.mode.public:
            src = self.board.read("source")
            assert self.board.status()["collect"] == "done"
            content = detailed(report["flags"])
            query = describe(report["flags"])
            if report["window_check"]:
                content += "\n窗口复核：" + describe_profile(src["profile"])
        else:
            content = report["summary"]
            query = ("connection stopped early" if report["early"] else
                     {"吞吐强度": "unusually high throughput", "时延与丢包": "persistent delay or packet loss",
                      "连接连续性": "network measurements"}[report["focus"]])
        system, count = self.context("analyst", query, "check_interruption", report["early"])
        system += "根据链路测量判断故障，明确的单链路中断优先。缺测不代表异常。"
        question = "整理专家建议复核" + report["focus"] + "，请独立核对全部证据。\n" + content
        if turn:
            question += "\n上轮结论已作废。本轮重新检查强度、连续性和质量是否分别满足条件。"
        scores = self.select("analyst", (system, count), question + "\n哪项与以上观测最符合？", ANSWERS, BALANCED)
        return {"logits": scores}

    def prepare_round(self, turn):
        if turn not in self.reports:
            if turn:
                self.board.reset("discard_uncertain_decision")
            graph = {"plan": ((), self.plan),
                     "collect": (("plan",), lambda plan: self.collect(plan, turn)),
                     "diagnose": (("collect",), lambda report: self.analyze(report, turn))}
            scores = self.board.request("diagnose", graph)["logits"]
            report = self.board.request("collect", graph)
            self.reports[turn] = (scores, report, self.board.request("plan", graph),
                                  list(self.calls), list(self.board.trace))
        return self.reports[turn]

    def run(self, seed):
        attempts = []
        for turn in range(self.mode.rounds):
            scores, report, plan, calls, trace = self.prepare_round(turn)
            vote = majority(scores, self.mode.voters, f"{seed}/{self.sequence}/{turn}", self.mode.greedy)
            attempts.append(dict(report=report, **vote))
            if not vote["failure"]:
                break
        k = vote["choice"]
        return {"id": self.record["id"], "status": "ok" if k is not None else "abstain",
                "faults": list(OPTIONS[k][0]) if k is not None else [], "nodes": [], "class": k,
                "attempts": attempts, "plan": plan, "trace": trace, "calls": calls,
                "escalate": vote["failure"]}
