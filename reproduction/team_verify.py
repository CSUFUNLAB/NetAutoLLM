"""Offline CPU audit. Replay classifier decisions without loading a model or using the network."""
import argparse
import contextlib
import io
import math
import tempfile
from pathlib import Path

from prepare import read, rows
from team_run import checksum, run
from team_score import evaluate, verify


def compare_events(left, right):
    if len(left) != len(right):
        raise ValueError("Missing predictions")
    for a, b in zip(left, right):
        for x, y in zip(a["attempts"], b["attempts"]):
            p, q = x.pop("probabilities"), y.pop("probabilities")
            if len(p) != len(q) or not all(math.isclose(v, w, rel_tol=1e-12, abs_tol=1e-15) for v, w in zip(p, q)):
                raise ValueError("Probability mismatch")
        if a != b:
            raise ValueError("Trace mismatch for " + a["id"])


def check(source, data):
    settings = verify(source)
    result = read(source / "comparison.json")
    if result["weak_labels_sha256"] != checksum(data / "labels.json"):
        raise ValueError("Weak labels mismatch")
    if settings["inputs_sha256"] != checksum(data / "evidence.jsonl"):
        raise ValueError("Evidence mismatch")
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        replay = Path(folder) / "trial"
        run(argparse.Namespace(data=data, base=None, replay=source, out=replay, history=None,
                               encoder=None, focused=settings.get("focused", False)))
        for name in settings["modes"]:
            if read(source / name / "seeds.json") != read(replay / name / "seeds.json"):
                raise ValueError("Decision or retry count mismatch: " + name)
            compare_events(list(rows(source / name / "predictions.jsonl")),
                           list(rows(replay / name / "predictions.jsonl")))
        # Recompute scores in a temporary directory with the original manifest and model metadata.
        import shutil
        sealed = Path(folder) / "sealed"
        for name in [*read(source / "frozen.json"), "frozen.json"]:
            (sealed / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / name, sealed / name)
        baseline = "qwen-flags" if "qwen" in settings["base"].lower() else "llama-flags"
        evaluate(sealed, data, source.parent / baseline, source.parent / "rule-links")
        if read(sealed / "comparison.json") != result:
            raise ValueError("Recomputed scores disagree")
    total = len(settings["modes"]) * len(settings["seeds"]) * settings["events"]
    print(source, total, "decisions verified")
    for part in ("review", "bounded_review"):
        folder = source / part
        if not folder.exists():
            continue
        audit = list(rows(folder / "reviews.jsonl"))
        main = list(rows(source / "full/predictions.jsonl"))
        if [x["id"] for x in main] != [x["id"] for x in audit]:
            raise ValueError("Review coverage mismatch")
        calls = {r["key"]: r["role"] for r in rows(folder / "calls.jsonl")}
        for p, r in zip(main, audit):
            if r["actions_executed"] or bool(r["proposals"]) != bool(p["class"]) or len(r["proposals"]) > 2:
                raise ValueError("Invalid offline workflow")
            for request in r["calls"]:
                if calls.get(request["call"]) != request["role"]:
                    raise ValueError("Missing model output")
            if r["outcome"] == "offline_checked" and r["proposals"][-1]["issues"]:
                raise ValueError("Accepted despite unresolved feedback")
        from collections import Counter
        stats = read(folder / "summary.json")
        if stats["outcomes"] != dict(Counter(r["outcome"] for r in audit)):
            raise ValueError("Outcome mismatch")
        pending = list(rows(folder / "pending.jsonl"))
        decisions = read(folder / "archive/decisions.json")
        if len(pending) != len(decisions) or stats["updates"] != dict(Counter(e["action"] for e in decisions)):
            raise ValueError("Archive count mismatch")
        if any(audit[c["sequence"]]["outcome"] not in {"offline_checked", "monitor"} for c in pending):
            raise ValueError("Unresolved case entered archive")
        print(folder, len(audit), "review records checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=Path("work"))
    args = parser.parse_args()
    for path in args.folders:
        check(path, args.data)
