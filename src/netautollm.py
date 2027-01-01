import subprocess
from collections import Counter
from statistics import mean

from data import FAULTS
from experts import messages, observe, plan_input
from memory import signature
from mitigation import ExecutionExpert, target_policy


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


def manage(event, model, memory, *, votes=3, online=False, backend="loopback", scripts=None, lab=None,
           rounds=2, threshold=.5, public_pool=True, private_pool=True, diagnostic_only=False):
    """One event shares observations and reports. Only reviewed cases persist."""
    if votes < 1 or votes % 2 == 0 or rounds < 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid voting configuration")
    observation = {"nodes": event["nodes"], "edges": event["edges"]}
    ids = set(map(int, observation["nodes"]))
    key = signature(observation)

    def ask(role, payload):
        cases = memory.lookup(role, key) if private_pool else []
        chat = messages(role, payload, private=private_pool, examples=cases)
        if role == "analyst":
            return model.ask(role, chat, votes)
        return model.ask(role, chat, 1)[0]

    task = plan_input(observation)
    tools = ask("planner", task).get("tools")
    if not (isinstance(tools, list) and tools and all(t in task["available"] for t in tools)):
        tools = task["available"]

    result = dict(id=event["id"], status="abstain", faults=[], nodes=[], mitigation="not_started")
    result["texts"] = {"decomposition": "采集 " + "、".join(tools) + "，分析诊断，定位根因，缓解与复盘"}
    for turn in range(rounds):
        selected = tools if turn == 0 else task["available"]
        public = observe(observation, selected)
        report = ask("collector", public)
        if valid_strings(report, ["summary"]) and valid_nodes(report.get("focus"), ids):
            report = dict(summary=report["summary"][:600], focus=report["focus"])
        else:
            report = dict(summary="", focus=[])
        result["texts"]["summary"] = report["summary"]
        if not public_pool:
            public = {"observed_ids": sorted(ids)}
        public["report"] = report
        diagnosis = vote(ask("analyst", public), ids, threshold)
        if diagnosis:
            break
    else:
        return result

    result.update(diagnosis, status="ok", report=report)
    if not diagnosis["faults"]:
        result["mitigation"] = "not_required"
        return result

    if diagnostic_only:
        result["mitigation"] = "skipped"
        return result
    policy = target_policy(observation["nodes"], diagnosis, backend, lab)
    if policy is None:
        result.update(mitigation="manual_review", reason="unsupported_fault_missing_pps_or_unapproved_target")
        return result

    context = {"diagnosis": diagnosis, "policy": policy}
    if public_pool:
        context["report"] = report
    expert = ExecutionExpert(ask, policy)
    result.update(policy=policy, checks=[])
    feedback = {}
    for _ in range(rounds):
        try:
            proposal = expert.generate(context, feedback)
        except ValueError as exc:
            feedback = {"feedback": str(exc)}
            result["checks"].append(dict(approve=False, **feedback))
            continue
        checked = ask("tester", {**context, "proposal": proposal})
        approved = checked.get("approve") is True and valid_strings(checked, ["feedback"])
        feedback = {"feedback": str(checked.get("feedback", "重新评估风险"))[:400]}
        result["checks"].append(dict(approve=approved, **feedback))
        if approved:
            break
    else:
        result["mitigation"] = "manual_review"
        return result

    result["proposal"] = proposal
    result["texts"]["plan"] = proposal["plan"]
    try:
        receipt = expert.execute(proposal["script"], scripts)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result.update(mitigation="execution_failed", reason=str(exc)[:480])
        return result
    result["execution"] = receipt
    if receipt.get("verified") is not True or receipt.get("restored") is not True:
        result["mitigation"] = "verification_failed"
        return result

    result["mitigation"] = "executed_verified"
    review = ask("reviewer", {**context, "proposal": proposal, "execution": receipt})
    result["review"] = review
    scores = review.get("scores")
    if (online and private_pool and valid_strings(review, ["case"]) and isinstance(scores, list)
            and len(scores) == 4 and all(type(v) in (int, float) and 0 <= v <= 10 for v in scores)):
        result["memory"] = memory.update("analyst", key, review["case"][:500], scores)
    return result
