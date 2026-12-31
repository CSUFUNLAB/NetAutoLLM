import argparse
from statistics import mean
from pathlib import Path

from frozen_roles import OPTIONS
from metrics import score
from panel_run import checksum
from prepare import rows, read, save


def evaluate(folder, data):
    manifest = read(folder / "frozen.json")
    for name, digest in manifest.items():
        if checksum(folder / name) != digest:
            raise ValueError("Changed input: " + name)
    conf = read(folder / "settings.json")
    if conf["inputs_sha256"] != checksum(data / "evidence.jsonl"):
        raise ValueError("Wrong evidence")
    labels = read(data / "labels.json")
    classes = [pair[0] for pair in OPTIONS]
    gold = {x["id"]: classes.index(tuple(sorted(x["faults"]))) for x in labels}
    results = {}
    for mode in conf["modes"]:
        path = folder / mode
        pred = list(rows(path / "predictions.jsonl"))
        trials = read(path / "seeds.json")
        counts = []
        for seed in conf["seeds"]:
            table = trials[str(seed)]
            if len(table) != len(gold) or {r[0] for r in table} != set(gold):
                raise ValueError("Missing or duplicate event")
            if not counts and table != [[r["id"], r["class"], len(r["attempts"])] for r in pred]:
                raise ValueError("Primary seed mismatch")
            counts.append(sum(gold[i] == k for i, k, _ in table))
        matrix = [[0] * 6 for _ in classes]
        for row in pred:
            k = row["class"]
            matrix[gold[row["id"]]][5 if k is None else k] += 1
        stats = score(labels, pred)
        results[mode] = dict(accuracy=counts[0]/len(gold), seed_counts=counts,
            mean_accuracy=mean(counts)/len(gold), correct=counts[0],
            abstained=sum(r[-1] for r in matrix), confusion_with_abstain=matrix,
            macro_recall=mean(r[j]/sum(r) for j, r in enumerate(matrix) if sum(r)),
            detection=stats["detection"], diagnosis=stats["diagnosis"])
        print(mode, "correct", counts[0], "abstained", results[mode]["abstained"], "seeds", counts)
    save(folder / "comparison.json", dict(results=results, classes=[v for _, v in OPTIONS],
                                          weak_labels_sha256=checksum(data / "labels.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("work"))
    args = parser.parse_args()
    evaluate(args.run, args.data)
