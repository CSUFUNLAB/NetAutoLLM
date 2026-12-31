"""Supervised control only. Can a small tree discriminate the same fault labels?

Each event is evaluated out of sample. Exclude any capture that shares any
injected root with the query. There is no LoRA or LLM in this control.
"""
from collections import Counter
from pathlib import Path
from statistics import median

from closed_set import OPTIONS
from prepare import read, rows, save

CLASSES = [k for k, _ in OPTIONS]
FIELDS = ("early", "rtt_gain", "max_p95", "max_p50", "typical", "loss")


def train_fold(labels, held):
    roots = set(held["roots"])
    return [x for x in labels if x["id"] != held["id"] and not roots.intersection(x["roots"])]


def impurity(y):
    n = sum(y.values())
    return n - sum(count*count for count in y.values())/n


def fit(samples, depth=4):
    """Binary CART using weighted Gini, deterministic tie breaks and no pruning."""
    labels = Counter(y for _, y in samples)
    leaf = min(labels, key=lambda y: (-labels[y], y))
    if depth == 0 or len(labels) == 1:
        return leaf
    best, split = impurity(labels), None
    for k in range(len(samples[0][0])):
        pairs = sorted((x[k], y) for x, y in samples)
        left, right = Counter(), labels.copy()
        for j, (v, y) in enumerate(pairs[:-1]):
            left[y] += 1
            right[y] -= 1
            if v == pairs[j+1][0]:
                continue
            cost = impurity(left) + impurity(right)
            if cost < best - 1e-10:
                best = cost
                split = k, (v+pairs[j+1][0])/2
    if split is None:
        return leaf
    k, threshold = split
    return (k, threshold, fit([(x, y) for x, y in samples if x[k] <= threshold], depth-1),
            fit([(x, y) for x, y in samples if x[k] > threshold], depth-1))


def predict_fold(features, training, query):
    fillers = {k: median([features[row["id"]][k] for row in training
                          if features[row["id"]][k] is not None] or [0.]) for k in FIELDS}

    def vector(item):
        return [fillers[k] if item[k] is None else item[k] for k in FIELDS]

    tree = fit([(vector(features[row["id"]]), CLASSES.index(tuple(sorted(row["faults"]))))
                for row in training])
    x = vector(query)
    while isinstance(tree, tuple):
        k, threshold, lower, higher = tree
        tree = lower if x[k] <= threshold else higher
    return tree


def check(folder):
    labels = read(folder/"labels.json")
    features = {r["id"]: r["profile"] for r in rows(folder/"links/profiles.jsonl")}
    results = []
    for query in labels:
        tr = train_fold(labels, query)
        ident = query["id"]
        guessed = predict_fold(features, tr, features[ident])
        actual = CLASSES.index(tuple(sorted(query["faults"])))
        results.append({"id": ident, "actual": actual, "predicted": guessed, "training_n": len(tr),
                        "class_seen": any(r["faults"] == query["faults"] for r in tr)})
    cm = [[0]*len(CLASSES) for _ in CLASSES]
    for r in results:
        cm[r["actual"]][r["predicted"]] += 1
    counts = [r[i] for i, r in enumerate(cm)]
    return {"method": "supervised depth-4 CART, event and overlapping root IDs excluded",
            "fields": FIELDS, "classes": [s for _,s in OPTIONS], "correct": sum(counts),
            "total": len(results), "confusion": cm, "macro_recall": sum(n/sum(row) for n, row in zip(counts, cm))/len(cm),
            "results": results}


if __name__ == "__main__":
    result = check(Path("work"))
    save(Path("runs/signal-check.json"), result)
    print(result["correct"], result["macro_recall"], result["confusion"])
