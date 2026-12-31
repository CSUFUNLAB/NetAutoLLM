"""Three scoped reviewers. The first vote is sealed before any cross-check."""
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean

from closed_set import BALANCED, OPTIONS
from collaboration import ANSWERS, MIN_PROB, TEMPERATURE, Mode, detailed
from diagnose_links import describe_profile
from focused_team import FocusedTeam
from frozen_roles import choices
from memory import Archive
from panel_tools import ROLES, TOOLS, streams
from prepare import read

VIEWS = {
    "continuity": "你负责连接连续性复核。检查同一接收端是否只有一条连接持续早停，区分短暂空窗和整体收尾。",
    "load": "你负责流量复核。检查同侧链路的相对强度和首末段变化，区分短时峰值、持续偏高和数量级激增。",
    "quality": "你负责链路质量复核。检查时延和丢包的持续性，区分瞬时拥塞和持续退化，任一项都可以提供独立证据。",
}
COMMON = "你负责全局复核。独立核对连接连续性、流量和链路质量。"
TASK = "请综合全局观测选择完整场景，允许并发。缺测不代表异常，明确的单链路中断优先。"


@dataclass(frozen=True)
class Variant:
    angles: bool = True
    scoped: bool = True
    notes: bool = True
    recheck: bool = True
    greedy: bool = False


MODES = {
    "full": Variant(),
    "no_notes": Variant(notes=False),
    "angles": Variant(scoped=False, notes=False),
    "common": Variant(angles=False, scoped=False, notes=False),
    "no_recheck": Variant(recheck=False),
    "greedy": Variant(greedy=True),
}

# Same three tool runs and same per-domain lookups in all four cells. Only
# access to these outputs and the instruction identifying the viewpoint vary.
FACTORIAL = {
    "A": Variant(angles=False, scoped=False),
    "B": Variant(angles=True, scoped=False),
    "C": Variant(angles=False, scoped=True),
    "D": Variant(angles=True, scoped=True),
}


class Desk:
    """A private specialist has one bound measurement function and one read-only index."""
    def __init__(self, role, vector, folder):
        self.role = role
        self.__measure = TOOLS[role]
        self.__index = Archive()
        self.__index.vector = vector
        entries = read(folder / (role + ".json"))
        if (not entries or any(e["role"] != role or not e["id"].startswith(role+"-") for e in entries)
                or len({e["id"] for e in entries}) != len(entries)):
            raise ValueError("Wrong private pool for " + role)
        self.__index.entries = entries

    def measure(self, flow):
        return self.__measure(flow)

    def retrieve(self, finding):
        if finding.role != self.role:
            raise PermissionError("Cross-role lookup")
        if not finding.measures:
            return None
        sim, idx = self.__index.nearest(self.role, finding.query)
        if idx is None or sim < .3:
            return None
        item = self.__index.entries[idx]
        return {"id": item["id"], "similarity": round(sim, 5), "note": item["note"]}


def offices(library, folder=None):
    folder = folder or Path(__file__).with_name("panel_notes")
    return {r: Desk(r, library.encoder.vector, folder) for r in ROLES}


def visible_note(role, mode, notes):
    if not mode.notes:
        return None
    if mode.scoped:
        return notes[role]
    selected = [notes[r] for r in ROLES if notes[r] is not None]
    if not selected:
        return None
    return dict(id="|".join(n["id"] for n in selected),
                similarity=[n["similarity"] for n in selected],
                note="".join(n["note"] for n in selected))


def instructions(role, mode, findings, note, report, profile, turn):
    system = (VIEWS[role] if mode.angles else COMMON) + TASK
    if mode.notes and note:
        system += ("本岗位经验，仅供核查：" if mode.scoped else "共享经验，仅供核查：") + note["note"]
    evidence = detailed(report["flags"])
    if mode.scoped and not turn:
        evidence += "\n专项观测：" + findings[role].text
    else:
        evidence += "\n核查观测：\n" + "\n".join(findings[r].text for r in ROLES)
    if turn:
        evidence += "\n补充原始量化摘要：" + describe_profile(profile)
        evidence += "\n上轮意见作废。对照三项观测重新独立判断。"
    return system, evidence + "\n哪项与以上观测最符合？"


def probability(logits):
    if len(logits) != len(OPTIONS) or not all(map(math.isfinite, logits)):
        raise ValueError("Expected five finite scores")
    weights = [math.exp((x-max(logits))/TEMPERATURE) for x in logits]
    return [v/sum(weights) for v in weights]


def vote(scores, seed, greedy=False):
    if set(scores) != set(ROLES):
        raise ValueError("A different distribution from each of the three desks is required")
    distributions = [probability(scores[r]) for r in ROLES]
    if greedy:
        picks = [p.index(max(p)) for p in distributions]
    else:
        picks = [random.Random(f"{seed}/{j}").choices(range(len(p)), weights=p, k=1)[0]
                 for j, p in enumerate(distributions)]
    winner, n = Counter(picks).most_common(1)[0]
    probs = [mean(x) for x in zip(*distributions)]
    failure = ("no_majority" if n < 2 else
               "low_probability" if probs[winner] < MIN_PROB else None)
    return dict(votes=picks, probabilities=probs, support=n, failure=failure,
                choice=winner if not failure else None)


class Panel(FocusedTeam):
    def __init__(self, engine, library, record, sequence, desks, mode):
        super().__init__(engine, library, Mode(), record, sequence, "full")
        self.desks, self.config = desks, mode
        self.rounds = {}

    def prepare_round(self, turn):
        if turn in self.rounds:
            return self.rounds[turn]
        if turn:
            self.board.reset("review_disagreement")
        src = self.board.read("source")
        flow = streams(json.loads(src["windows"]))
        findings = {r: self.desks[r].measure(flow) for r in ROLES}
        notes = {r: self.desks[r].retrieve(findings[r]) for r in ROLES} if self.config.notes else {}
        graph = {"plan": ((), self.plan),
                 "collect": (("plan",), lambda plan: self.collect(plan, turn))}
        secret = {}

        def review(role, report):
            note = visible_note(role, self.config, notes)
            sys, q = instructions(role, self.config, findings, note, report, src["profile"], turn)
            # In the common-prompt control re-use its one distribution, as in V3.
            tag = "analyst_" + role if self.config.angles else "analyst_common"
            scores, key = choices(self.model, tag, sys, q, ANSWERS, BALANCED)
            self.calls.append({"role": tag, "call": key,
                               "retrieved": len(note["id"].split("|")) if note else 0})
            secret[role] = {"call": key, "logits": scores, "probabilities": probability(scores),
                            "top": scores.index(max(scores)), "finding": findings[role].text,
                            "case_id": note["id"] if note else None,
                            "similarity": note["similarity"] if note else None}
            # No reviewer reads another reviewer's private note, vote or logits.
            return {"sealed": True}

        for role in ROLES:
            graph[role] = (("collect",), lambda report, r=role: review(r, report))
        graph["sealed"] = (ROLES, lambda *results: all(x["sealed"] for x in results))
        if not self.board.request("sealed", graph):
            raise ValueError("A review was not sealed")
        self.rounds[turn] = (secret, self.board.request("collect", graph),
                             self.board.request("plan", graph), list(self.calls), list(self.board.trace))
        return self.rounds[turn]

    def run(self, seed, mode=None):
        mode = mode or self.config
        if replace(mode, greedy=self.config.greedy, recheck=self.config.recheck) != self.config:
            raise ValueError("Cannot reuse scores across different prompts")
        attempts = []
        for turn in range(1+int(mode.recheck)):
            secret, report, plan, calls, trace = self.prepare_round(turn)
            section = vote({r: s["logits"] for r, s in secret.items()},
                           f"{seed}/{self.sequence}/{turn}", mode.greedy)
            divided = len(set(section["votes"])) > 1
            retry = bool(not turn and mode.recheck and (divided or section["failure"]))
            attempts.append(dict(report=report, reviewers=secret, retry=retry, **section))
            if not retry:
                break
        k = section["choice"]
        return {"id": self.record["id"], "status": "ok" if k is not None else "abstain",
                "faults": list(OPTIONS[k][0]) if k is not None else [], "nodes": [], "class": k,
                "attempts": attempts, "plan": plan, "trace": trace, "calls": calls,
                "escalate": section["failure"]}
