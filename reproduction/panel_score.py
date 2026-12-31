"""Verify a sealed run, then measure paired changes, dissent and private retrieval."""
import argparse
import contextlib
import io
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from closed_set import OPTIONS
from panel import ROLES
from panel_run import main as rerun
from prepare import read, rows, save
from team_run import checksum
from team_score import classify, summary, verify


def check_replay(run, data, settings):
    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        folder = Path(tmp) / "replay"
        rerun(argparse.Namespace(replay=run, base=None, encoder=None, server=None,
                                limit=None, out=folder, data=data))
        for mode in settings["modes"]:
            if read(run / mode / "seeds.json") != read(folder / mode / "seeds.json"):
                raise ValueError("Decision mismatch " + mode)
            a = list(rows(run / mode / "predictions.jsonl"))
            b = list(rows(folder / mode / "predictions.jsonl"))
            for left, right in zip(a, b):
                for x, y in zip(left["attempts"], right["attempts"]):
                    for z in (x, y):
                        z["probabilities"] = [round(p, 10) for p in z["probabilities"]]
                        for review in z.get("reviewers", {}).values():
                            review["probabilities"] = [round(p, 10) for p in review["probabilities"]]
            if a != b:
                raise ValueError("Replay trace mismatch " + mode)


def diversity(records, gold):
    tally, hits, agree = Counter(), Counter(), Counter()
    note_usage = Counter()
    cases = []
    for row in records:
        label = gold[row["id"]]
        attempt = row["attempts"][0]
        reviews = attempt["reviewers"]
        selected = [reviews[r]["top"] for r in ROLES]
        agree[str(len(set(selected)))] += 1
        tally["sampled_split"] += int(len(set(attempt["votes"])) > 1)
        for role, pred in zip(ROLES, selected):
            hits[role] += pred == label
            if reviews[role]["case_id"]:
                note_usage[reviews[role]["case_id"]] += 1
        final = row["class"]
        if label in selected:
            tally["any_top_correct"] += 1
            if final != label:
                tally["correct_option_lost"] += 1
            if selected.count(label) == 1:
                tally["one_top_correct"] += 1
        else:
            tally["all_top_wrong"] += 1
            if final == label:
                tally["rescued"] += 1
        cases.append(dict(id=row["id"], truth=label, first_top=selected,
                          sampled=attempt["votes"], final=final))
    return dict(first_top_by_role=dict(hits), distinct_first_tops=dict(agree),
                retrievals=dict(note_usage), events=cases, **tally)


def evaluate(run, data):
    settings = verify(run)
    if settings["inputs_sha256"] != checksum(data / "evidence.jsonl"):
        raise ValueError("Wrong inputs")
    check_replay(run, data, settings)
    labels = read(data / "labels.json")
    gold = {r["id"]: classify(r["faults"]) for r in labels}
    samples = {k: list(rows(run / k / "predictions.jsonl")) for k in settings["modes"]}
    ref = {row["id"]: row["class"] for row in samples["v3"]}
    metrics = {}
    for name, preds in samples.items():
        stats = summary(labels, preds, ref)
        sweep = read(run / name / "seeds.json")
        counts, covered = [], []
        for seed in settings["seeds"]:
            table = sweep[str(seed)]
            if set(x[0] for x in table) != set(gold) or len(table) != len(gold):
                raise ValueError("Seed IDs do not match truth")
            if not counts and table != [[p["id"], p["class"], len(p["attempts"])] for p in preds]:
                raise ValueError("First seed mismatch")
            counts.append(sum(gold[i] == k for i,k,_ in table))
            covered.append(sum(k is not None for _,k,_ in table))
        stats.update(mean_accuracy=mean(counts)/len(labels), seed_counts=counts,
                     mean_coverage=mean(covered)/len(labels), seed_covered=covered)
        if name != "v3":
            stats["diversity"] = diversity(preds, gold)
        metrics[name] = stats
        print(name, "correct", stats["correct"], "abstain", len(stats["abstained"]),
              "fixed", len(stats["fixed"]), "lost", len(stats["lost"]), "seeds", counts)
    result = {"results": metrics, "reference": "v3", "classes": [s for _,s in OPTIONS],
              "weak_labels_sha256": checksum(data / "labels.json"), "role_order": list(ROLES)}
    path = run / "comparison.json"
    if path.exists() and read(path) != result:
        raise ValueError("Existing comparison changed")
    if not path.exists():
        save(path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("work"))
    args = parser.parse_args()
    evaluate(args.run, args.data)
