"""Offline behavior tree. Only typed data transformations can be invoked."""
from collections import Counter
from statistics import mean
from time import perf_counter

from experts import messages, observe, plan_input
from memory import Archive, signature
from prepare import FAULTS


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


class Tree:
    """Sequence(plan, retry(collect, diagnose), if_fault(revise(propose, verify), review))."""
    def __init__(self, engine, votes=3, rounds=2, public=True, private=True, archive=None,
                 online=False, diagnostic_only=False, threshold=.5):
        if votes < 1 or votes % 2 == 0 or rounds < 1 or not 0 <= threshold <= 1:
            raise ValueError("Invalid voters, retry count or threshold")
        self.engine, self.votes, self.rounds = engine, votes, rounds
        self.public, self.private = public, private
        self.archive = archive or Archive()
        self.online, self.diagnostic_only, self.threshold = online, diagnostic_only, threshold

    def run(self, evidence):
        started = perf_counter()
        labels_free = {"nodes": evidence["nodes"], "edges": evidence["edges"]}
        ids = set(map(int, labels_free["nodes"]))
        key = signature(labels_free)
        events, texts = [], {}
        result = {"id": evidence["id"], "trace": events, "texts": texts, "status": "abstain",
                  "faults": [], "nodes": [], "mitigation": "not_started"}

        def ask(role, data, count=1):
            cases = self.archive.lookup(role, key) if self.private else []
            start = perf_counter()
            answer = self.engine.ask(role, messages(role, data, self.private, cases), count)
            events.append({"role": role, "seconds": round(perf_counter()-start, 3),
                           "output": answer, "retrieved": len(cases)})
            return answer[0] if count == 1 and role != "analyst" else answer

        def finish():
            result["seconds"] = round(perf_counter()-started, 3)
            return result

        task = plan_input(labels_free)
        plan = ask("planner", task)
        tools = plan.get("tools")
        if not (isinstance(tools, list) and tools and all(t in task["available"] for t in tools)):
            tools = task["available"]
            events[-1]["fallback"] = "all_available"
        texts["decomposition"] = "采集 " + "、".join(tools) + "，分析诊断，定位根因，制定建议，审核，复盘"
        for turn in range(self.rounds):
            obs = observe(labels_free, tools if turn == 0 else task["available"])
            report = ask("collector", obs)
            if not (valid_strings(report, ["summary"]) and valid_nodes(report.get("focus"), ids)):
                report = {"summary": "", "focus": []}
                events[-1]["invalid"] = True
            else:
                report = {"summary": report["summary"][:600], "focus": report["focus"]}
            texts["summary"] = report["summary"]
            payload = {**obs, "report": report} if self.public else {
                "observed_ids": sorted(ids), "report": report}
            answers = ask("analyst", payload, self.votes)
            diag = vote(answers, ids, self.threshold)
            if diag is not None:
                break
            events[-1]["failure"] = "no_confident_majority"
        if diag is None:
            result["reason"] = "no_confident_majority"
            return finish()
        result.update(diag, status="ok")
        if not diag["faults"] or self.diagnostic_only:
            result["mitigation"] = "not_required" if not diag["faults"] else "skipped"
            return finish()

        context = {"diagnosis": {k: diag[k] for k in ("faults", "nodes", "confidence")}}
        if self.public:
            context["report"] = report
        feedback = {}
        for _ in range(self.rounds):
            proposed = ask("executor", {**context, **feedback})
            if not valid_strings(proposed, ("plan", "check", "rollback")):
                feedback = {"feedback": "请补全范围、验收和回退方式"}
                continue
            proposed = {k: proposed[k][:700] for k in ("plan", "check", "rollback")}
            tested = ask("tester", {**context, "proposal": proposed})
            if tested.get("approve") is True and valid_strings(tested, ["feedback"]):
                result["mitigation"] = "reviewed_offline"
                texts["plan"] = proposed["plan"]
                break
            feedback = {"feedback": str(tested.get("feedback", "重新评估风险"))[:400]}
        else:
            result["mitigation"] = "manual_review"
            return finish()
        reviewed = ask("reviewer", {**context, "proposal": proposed, "approved": True})
        scores = reviewed.get("scores")
        if (self.private and self.online and valid_strings(reviewed, ["case"])
                and isinstance(scores, list) and len(scores) == 4
                and all(type(v) in (int, float) and 0 <= v <= 10 for v in scores)):
            result["memory"] = self.archive.update("analyst", key, reviewed["case"][:500], scores)
        return finish()
