"""Build reproducible *synthetic* role exercises, never using any measured capture."""
import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path

from experts import ROLES, messages, plan_input
from prepare import dumps, read, save

LEGACY_ROLES = {"统筹专家": "planner", "数据整理专家": "collector", "数据推理专家": "analyst",
                "数据测试专家": "tester", "复盘专家": "reviewer"}
SCENARIOS = [(), ("appdown",), ("traffic",), ("delayloss",), ("traffic", "delayloss"),
             ("cpu",), ("signal",)]
ACTIONS = {
    "appdown": "核对进程健康检查，沙箱验证服务恢复",
    "traffic": "比对流量来源，模拟异常流量限速并保留关键业务",
    "delayloss": "核查链路队列并离线比较备用路径",
    "signal": "检查接入点覆盖与漫游质量",
    "cpu": "核查高耗资源进程并模拟分担负载",
    "nodedown": "检查节点供电和心跳并评估冗余切换",
    "firewall": "复核规则变更记录并比较已知可用配置",
}


def proposal(diagnosis):
    return {"plan": "节点" + str(diagnosis["nodes"]) + "，" +
            "，".join(ACTIONS[x] for x in diagnosis["faults"]),
            "check": "对照基线复核连通性、丢包、时延与业务可用性",
            "rollback": "若关键指标恶化则撤回候选变更，恢复先前快照"}


def exercise(rng, kinds):
    n = rng.randint(3, 16)
    ids = sorted(rng.sample(range(1, 28), n))
    roots = rng.sample(ids, len(kinds))
    device = "cpu" in kinds or "signal" in kinds or rng.random() > .35
    flow = "traffic" in kinds or rng.random() > .4
    nodes = {}
    for i in ids:
        v = {"kbps": rng.randint(120, 850), "tail_ratio": round(rng.uniform(.8, 1.2), 2),
             "early_end_s": rng.choice([0, 0, 10]), "gap_pct": rng.randint(0, 15),
             "zero_pct": 0, "peak_ratio": round(rng.uniform(1.1, 2.5), 2),
             "loss_max": round(rng.uniform(0, 1.5), 2), "rtt_max": rng.randint(10, 70)}
        if device:
            v.update(cpu_max=rng.randint(10, 55), signal_min=rng.randint(70, 100))
        if flow:
            v["pps_max"] = rng.randint(5, 100)
        nodes[str(i)] = v
    cues = []
    for k, i in zip(kinds, roots):
        key, value = {
            "appdown": ("early_end_s", rng.randint(50, 140)),
            "traffic": ("pps_max", rng.randint(400, 2500)),
            "delayloss": ("loss_max", rng.randint(25, 70)),
            "signal": ("signal_min", rng.randint(10, 30)),
            "cpu": ("cpu_max", rng.randint(95, 100)),
        }[k]
        v = nodes[str(i)]
        v[key] = value
        if k == "appdown":
            v["tail_ratio"] = round(rng.uniform(.1, .8), 2)
        if k == "delayloss":
            v["rtt_max"] = rng.randint(210, 600)
        cues.append(f"节点{i}的{key}为{value}")
    obs = {"nodes": nodes, "edges": [[rng.choice(ids[:j]), ids[j]] for j in range(1, n)]}
    p = plan_input(obs)
    yield "planner", p, {"tools": p["available"]}
    report = {"summary": "，".join(cues) or "各节点指标平稳，未见明显异常", "focus": roots}
    yield "collector", obs, report
    diag = {"faults": sorted(kinds), "nodes": roots, "confidence": .92}
    yield "analyst", {**obs, "report": report}, diag
    if not roots:
        return
    task = {"diagnosis": diag, "report": report}
    plan = proposal(diag)
    yield "executor", task, plan
    good = rng.random() > .45
    check_plan = plan if good else {**plan, "rollback": ""}
    yield "tester", {**task, "proposal": check_plan}, {
        "approve": good, "feedback": "范围明确，可在沙箱核验" if good else "缺少明确回退方式，需补充"}
    yield "reviewer", {**task, "proposal": plan, "approved": True}, {
        "case": report["summary"] + "，对比相邻节点后怀疑" + "、".join(kinds) +
                "。建议" + plan["plan"] + "，效果待验证。", "scores": [8, 8, 8, 9]}


def build(out, count, seed, legacy=None):
    out.mkdir(parents=True, exist_ok=True)
    rng, used, totals = random.Random(seed), set(), Counter()

    def records():
        if legacy:
            for row in read(legacy):
                role = LEGACY_ROLES[row["role"]]
                for conv in row["conversations"]:
                    yield role, [{"role": "system", "content": row["role"] + "。" + row["role_description"]},
                                 {"role": "user", "content": conv["user_input"]}], conv["assistant_response"]
        else:
            for i in range(count):
                for role, q, a in exercise(rng, SCENARIOS[i % len(SCENARIOS)]):
                    yield role, messages(role, q), dumps(a)

    source = "legacy" if legacy else "synthetic"
    with (out / "examples.jsonl").open("w", encoding="utf-8") as f:
        for role, prompt, answer in records():
            group = hashlib.sha256(dumps(prompt).encode()).hexdigest()
            if (group, answer) in used:
                continue
            used.add((group, answer))
            f.write(dumps({"role": role, "source": source, "group": group,
                           "messages": prompt + [{"role": "assistant", "content": answer}]}) + "\n")
            totals[role] += 1
    save(out / "corpus.json", {"source": source, "seed": seed, "counts": dict(totals),
                               "missing_roles": sorted(set(ROLES) - set(totals))})
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("synthetic"))
    parser.add_argument("--count", type=int, default=140)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--legacy", type=Path, help="Only import legacy prompt/response pairs")
    a = parser.parse_args()
    print(build(a.out, a.count, a.seed, a.legacy))
