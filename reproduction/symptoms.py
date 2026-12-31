"""Descriptive tool flags for a development experiment. Not calibrated service limits."""
import argparse
from pathlib import Path

from closed_set import OPTIONS, evaluate
from prepare import rows, read, save, dumps


def flag(value, threshold):
    return None if value is None else value >= threshold


def symptoms(p, scale=1.):
    # Pilot cutoffs are deliberately exposed. Never use family, ID, day or presence of log files.
    rate = p["max_p95"]
    ratio = rate / p["typical"] if p["typical"] and rate is not None else None
    extreme = flag(ratio, 10 * scale) or flag(rate, 10000 * scale)
    raised = flag(ratio, 3 * scale) or flag(rate, 1000 * scale)
    return {"early": flag(p["early"], 60 * scale), "lag": flag(p["rtt_gain"], 200 * scale),
            "loss": flag(p["loss"], 5 * scale),
            "load": None if rate is None else "extreme" if extreme else "raised" if raised else "usual"}


def rule(s):
    if s["early"]:
        return 1
    if s["lag"] or s["loss"]:
        return 4 if s["load"] == "extreme" else 3
    return 2 if s["load"] in ("raised", "extreme") else 0


def prompt(profile, order):
    from closed_set import LETTERS
    flags = symptoms(profile)
    status = {True: "有", False: "无", None: "缺测"}
    load = {"extreme": "极高，超过常态一个数量级或更高",
            "raised": "偏高，但没有达到数量级突增", "usual": "平稳", None: "缺测"}
    descriptions = [
        "正常运行，负载平稳，质量和连续性没有明显问题",
        "应用崩溃，特征为其他业务仍在传输而单条连接提前停止",
        "异常流量，负载升高但没有独立的持续时延或丢包现象",
        "时延或丢包，质量显著恶化，但没有数量级的流量激增",
        "并发故障，极高负载与持续时延或丢包同时存在",
    ]
    user = (f"负载水平：{load[flags['load']]}。\n"
            f"持续时延上升：{status[flags['lag']]}。\n"
            f"持续丢包：{status[flags['loss']]}。\n"
            f"单条连接明显提前停止：{status[flags['early']]}。\n"
            "哪项与以上观测最符合？只答一个选项字母。\n" +
            "\n".join(f"{letter}. {descriptions[i]}" for letter, i in zip(LETTERS, order)))
    return [{"role": "system", "content": "你负责根据链路测量判断故障，明确的单链路中断优先。缺测不代表异常。"},
            {"role": "user", "content": user}]


def evaluate_rules(folder, out):
    records = list(rows(folder/"links/profiles.jsonl"))
    predictions = {}
    for scale in (.75, 1., 1.25):
        candidates = []
        for rec in records:
            s = symptoms(rec["profile"], scale)
            k = rule(s)
            candidates.append({"id": rec["id"], "symptoms": s, "status": "ok", "faults": list(OPTIONS[k][0]),
                               "nodes": [], "votes": [k]})
        predictions[scale] = candidates
    labels = read(folder/"labels.json")
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for scale, candidates in predictions.items():
        stats = evaluate(labels, candidates)
        report[str(scale)] = stats
        print(scale, stats["correct"], stats["macro_recall_5"], stats["confusion_actual_by_predicted"])
    save(out/"metrics.json", report)
    with (out/"predictions.jsonl").open("w", encoding="utf-8") as f:
        for rec in predictions[1.]:
            f.write(dumps(rec)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("runs/rule-links"))
    args = parser.parse_args()
    evaluate_rules(args.data, args.out)
