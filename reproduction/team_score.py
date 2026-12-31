"""Join weak labels only after verifying the frozen run. Abstentions are always errors."""
import argparse
import statistics
from collections import Counter
from pathlib import Path

from closed_set import OPTIONS
from metrics import score
from prepare import read, rows, save
from team_run import checksum


def verify(run):
    manifest = read(run / "frozen.json")
    for name, digest in manifest.items():
        if checksum(run / name) != digest:
            raise ValueError("Changed file " + name)
    settings = read(run / "settings.json")
    for mode in settings["modes"]:
        for name in ["predictions.jsonl", "seeds.json"]:
            if mode + "/" + name not in manifest:
                raise ValueError("Unsealed predictions")
    return settings


def classify(faults):
    return [o[0] for o in OPTIONS].index(tuple(sorted(faults)))


def summary(labels, pred, reference):
    metrics = score(labels, pred)
    gold = {x["id"]: classify(x["faults"]) for x in labels}
    matrix = [[0]*6 for _ in OPTIONS]
    fixed, lost, rejected = [], [], []
    for r in pred:
        i = r["id"]
        if r["status"] not in ("abstain", "ok"):
            raise ValueError("Bad prediction")
        k = classify(r["faults"]) if r["status"] == "ok" else 5
        if "class" in r and r["class"] != (k if k != 5 else None):
            raise ValueError("Class mismatch")
        matrix[gold[i]][k] += 1
        if k == 5:
            rejected.append(i)
        if k == gold[i] and reference[i] != gold[i]:
            fixed.append(i)
        if k != gold[i] and reference[i] == gold[i]:
            lost.append(i)
    recalls = [row[i]/sum(row) for i, row in enumerate(matrix) if sum(row)]
    correct = sum(row[i] for i, row in enumerate(matrix))
    n = len(pred)
    return dict(n=n, correct=correct, accuracy=correct/n, macro_recall=statistics.mean(recalls),
                coverage=metrics["coverage"], detection=metrics["detection"], diagnosis=metrics["diagnosis"],
                confusion_with_abstain=matrix, abstained=rejected, fixed=fixed, lost=lost,
                retries=sum(len(p.get("attempts", [])) > 1 for p in pred),
                first_failures=dict(Counter(p["attempts"][0]["failure"] for p in pred
                                 if p.get("attempts") and p["attempts"][0]["failure"])))


def evaluate(run, data, baseline, rules):
    settings = verify(run)
    before = read(baseline / "settings.json")
    if before["adapters"] or settings["adapters"] or any(
            before[k] != settings[k] for k in ("profiles_sha256", "windows_sha256", "orders", "base")):
        raise ValueError("Baseline or input mismatch")
    labels = read(data / "labels.json")
    old = list(rows(baseline / "symptoms/predictions.jsonl"))
    reference = {r["id"]: classify(r["faults"]) for r in old}
    stats = {"v1": summary(labels, old, reference),
             "rule": summary(labels, list(rows(rules / "predictions.jsonl")), reference)}
    gold = {r["id"]: classify(r["faults"]) for r in labels}
    for name in settings["modes"]:
        pred = list(rows(run / name / "predictions.jsonl"))
        metric = summary(labels, pred, reference)
        sweep = read(run / name / "seeds.json")
        counts, covered = [], []
        for seed in settings["seeds"]:
            trial = sweep[str(seed)]
            if len(trial) != len(gold) or {x[0] for x in trial} != set(gold):
                raise ValueError("Missing event")
            if not counts and trial != [[p["id"], p["class"], len(p["attempts"])] for p in pred]:
                raise ValueError("Primary run is not first seed")
            counts.append(sum(gold[i] == k for i, k, _ in trial))
            covered.append(sum(k is not None for _, k, _ in trial))
        stats[name] = dict(metric, seed_counts=counts, seed_covered=covered,
                           mean_accuracy=statistics.mean(counts)/len(gold),
                           mean_coverage=statistics.mean(covered)/len(gold))
    for k, m in stats.items():
        print(k, m["correct"], "abstain", len(m["abstained"]), "retry", m["retries"],
              "macro", round(100*m["macro_recall"], 2), "seeds", m.get("seed_counts"))
    save(run / "comparison.json", dict(classes=[v for _, v in OPTIONS], extra_column="abstain",
         weak_labels_sha256=checksum(data / "labels.json"), results=stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/llama-flags"))
    parser.add_argument("--rules", type=Path, default=Path("runs/rule-links"))
    parser.add_argument("--data", type=Path, default=Path("work"))
    args = parser.parse_args()
    evaluate(args.run, args.data, args.baseline, args.rules)
