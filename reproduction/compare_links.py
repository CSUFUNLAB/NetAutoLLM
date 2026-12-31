"""Recompute all metrics and pair old/new predictions by event, never by row order."""
from pathlib import Path
from collections import Counter
import hashlib
import gzip
import json
from statistics import median
from datetime import datetime, timezone

from closed_set import OPTIONS, BALANCED, decide, evaluate
from prepare import rows, save, read
from signal_check import check
from symptoms import symptoms, rule


def audit_days(gold):
    """Post-hoc confounding check. Time and directory labels never enter the prompt."""
    path = Path("work/windows.jsonl")
    stamps = {key: [] for key in gold}
    if not path.exists():
        path = Path("work/windows.jsonl.gz")
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as stream:
        for line in stream:
            i, _, _, _, t, _ = json.loads(line)
            stamps[i].append(t)
    days = {}
    for i, samples in stamps.items():
        day = datetime.fromtimestamp(median(samples), timezone.utc).date().isoformat()
        days.setdefault(day, Counter())["+".join(gold[i]) or "normal"] += 1
    return dict(sorted(days.items()))


def compare():
    root = Path("runs")
    labels = read("work/labels.json")
    gold = {r["id"]: r["faults"] for r in labels}
    src = Path("work/links/profiles.jsonl")
    profiles = {r["id"]: r["profile"] for r in rows(src)}
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    assert set(profiles) == set(gold) and len(gold) == len(labels)
    rules = list(rows(root/"rule-links/predictions.jsonl"))
    rule_lookup = {r["id"]: r["faults"] for r in rules}
    assert rule_lookup == {i: list(OPTIONS[rule(symptoms(p))][0]) for i, p in profiles.items()}
    rm = evaluate(labels, rules)
    assert rm == read(root/"rule-links/metrics.json")["1.0"]
    tree = check(Path("work"))
    assert tree["confusion"] == read(root/"signal-check.json")["confusion"]
    out = {"n": len(labels), "profiles_sha256": digest, "rules": rm,
           "supervised_control": {k: v for k, v in tree.items() if k != "results"}}
    for model in ("llama", "qwen"):
        old = root/f"{model}-rotate75"
        links = root/f"{model}-links"
        flags = root/f"{model}-flags"
        runs = {"original": old, "profile": links/"profile", "guided": links/"guided",
                "symptoms": flags/"symptoms"}
        reference = read(old/"settings.json")
        for folder in (links, flags):
            cfg = read(folder/"settings.json")
            assert cfg["profiles_sha256"] == digest and cfg["base"] == reference["base"]
            assert cfg["adapters"] is None and cfg["orders"] == reference["orders"] == BALANCED
        baseline = {}
        out[model] = {}
        for mode, directory in runs.items():
            predictions = list(rows(directory/"predictions.jsonl"))
            for rec in predictions:
                index, votes = decide(rec["logits"], BALANCED)
                assert rec["votes"] == votes and rec["faults"] == list(OPTIONS[index][0])
            result = evaluate(labels, predictions)
            assert result == read(directory/"metrics.json")
            current = {r["id"]: r["faults"] for r in predictions}
            if mode == "original":
                baseline = current
            result["fixed"] = sum(v == gold[i] != baseline[i] for i, v in current.items())
            result["regressed"] = sum(v != gold[i] == baseline[i] for i, v in current.items())
            result["rule_agreement"] = sum(v == rule_lookup[i] for i, v in current.items())
            result["predicted_counts"] = dict(Counter("+".join(v) or "normal" for v in current.values()))
            out[model][mode] = result
            print(model, mode, result["correct"], result["macro_recall_5"],
                  result["fixed"], result["regressed"], result["rule_agreement"])
    out["utc_days"] = audit_days(gold)
    save(root/"link-comparison.json", out)


if __name__ == "__main__":
    compare()
