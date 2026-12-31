"""One vote per independent capture. No division by missing classes."""
import argparse
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from prepare import dumps, read, rows, save


def ratio(a, b):
    return round(a / b, 6) if b else None


def prf(tp, predicted, actual):
    return {"precision": ratio(tp, predicted), "recall": ratio(tp, actual),
            "f1": ratio(2 * tp, predicted + actual)}


def score(labels, predictions):
    truth = {r["id"]: r for r in labels}
    pred = {r["id"]: r for r in predictions}
    if not truth or len(truth) != len(labels) or len(pred) != len(predictions) or set(pred) != set(truth):
        raise ValueError("Need exactly one prediction per selected capture")
    cm, actual, predicted, correct, kinds = (Counter() for _ in range(5))
    exact = covered = all_positive = valid_roots = root_cases = root_total = 0
    hits = {k: Counter() for k in (1, 2, 3)}
    for ident, label in truth.items():
        p = pred[ident]
        gold, roots = set(label["faults"]), set(label["roots"])
        guess = set(p["faults"]) if p["status"] == "ok" else None
        cm[("P" if gold else "N") + ("?" if guess is None else "P" if guess else "N")] += 1
        all_positive += bool(gold)
        covered += guess is not None
        exact += gold == guess
        scenario = "+".join(sorted(gold)) or "normal"
        kinds[scenario, "total"] += 1
        kinds[scenario, "correct"] += gold == guess
        actual.update(gold)
        predicted.update(guess or set())
        correct.update(gold & (guess or set()))
        if not roots:
            continue
        root_cases += 1
        root_total += len(roots)
        eligible = not label.get("missing_roots")
        valid_roots += eligible
        for k, cnt in hits.items():
            ranked = set(p["nodes"][:k]) if guess else set()
            n = len(roots & ranked)
            cnt["tp"] += n
            cnt["pred"] += len(ranked)
            cnt["hit"] += n > 0
            cnt["complete"] += roots <= ranked
            cnt["observable_hit"] += eligible and n > 0
    n = len(labels)
    pos, neg = all_positive, n - all_positive
    detection = {**prf(cm["PP"], cm["PP"] + cm["NP"], pos),
                 "accuracy": ratio(cm["PP"] + cm["NN"], n), "specificity": ratio(cm["NN"], neg),
                 "balanced_accuracy": round((cm["PP"]/pos + cm["NN"]/neg)/2, 6) if pos and neg else None,
                 "truth_prediction": dict(cm), "always_anomaly_accuracy": ratio(pos, n)}
    per_class = {k: prf(correct[k], predicted[k], actual[k]) for k in sorted(actual.keys() | predicted.keys())}
    diagnosis = {"set_accuracy": ratio(exact, n), "micro": prf(sum(correct.values()), sum(predicted.values()),
                                                             sum(actual.values())), "per_class": per_class,
                 "macro_f1_supported": round(mean(per_class[k]["f1"] for k in actual), 6) if actual else None,
                 "by_scenario": {s: {"n": count, "exact": ratio(kinds[s, "correct"], count)}
                                 for (s, key), count in kinds.items() if key == "total"}}
    location = {"cases": root_cases, "all_roots_observable": valid_roots}
    for k, c in hits.items():
        location[f"top{k}"] = {**prf(c["tp"], c["pred"], root_total), "any_hit": ratio(c["hit"], root_cases),
                              "all_hit": ratio(c["complete"], root_cases),
                              "observable_any_hit": ratio(c["observable_hit"], valid_roots)}
    return {"n": n, "coverage": ratio(covered, n), "detection": detection, "diagnosis": diagnosis,
            "location": location, "mean_seconds": round(mean(p.get("seconds", 0) for p in predictions), 4)}


def rouge(reference, candidate):
    # CJK characters and alphanumeric tokens. Fixed tokenization for all methods.
    def tokens(s):
        return re.findall(r"[\u3400-\u9fff]|[a-z0-9]+", s.lower())
    ref, hyp = tokens(reference), tokens(candidate)
    if not ref:
        raise ValueError("Empty reference")
    out = {}
    for n in (1, 2):
        def grams(seq):
            return Counter(tuple(seq[i:i+n]) for i in range(len(seq)-n+1))
        x, y = grams(ref), grams(hyp)
        out[str(n)] = prf(sum((x & y).values()), sum(y.values()), sum(x.values()))
    dp = [0] * (len(hyp) + 1)
    for a in ref:
        prev, dp = dp, [0]
        for j, b in enumerate(hyp):
            dp.append(prev[j] + 1 if a == b else max(prev[j+1], dp[-1]))
    out["L"] = prf(dp[-1], len(hyp), len(ref))
    return out


def text_eval(refs, preds):
    by_id = {p["id"]: p for p in preds}
    values = []
    for item in refs:
        p = by_id[item["id"]]
        for field in ("summary", "plan", "decomposition"):
            if item.get(field):
                values.append(rouge(item[field], p["texts"].get(field, "")))
    if not values:
        raise ValueError("Supply reference texts")
    return {"n_texts": len(values), "rouge": {
        k: {m: mean(row[k][m] or 0 for row in values) for m in ("precision", "recall", "f1")}
        for k in ("1", "2", "L")}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--labels", type=Path, default=Path("work/labels.json"))
    ap.add_argument("--references", type=Path)
    a = ap.parse_args()
    preds = list(rows(a.predictions))
    result = score(read(a.labels), preds)
    if a.references:
        result["text"] = text_eval(read(a.references), preds)
    print(dumps(result))
