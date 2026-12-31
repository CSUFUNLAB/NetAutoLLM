"""Replay saved evidence and only join weak labels after finalizing predictions."""
import argparse
import hashlib
import os
from pathlib import Path

from backends import LocalLLM, Rules
from memory import Archive
from metrics import score
from pipeline import Tree
from prepare import dumps, read, rows, save


def replay(a):
    if a.engine == "rules" and (a.adapters or a.shared or a.votes != 1):
        raise ValueError("Use --votes 1 and no adapters for the deterministic baseline")
    if a.online and (a.no_private or a.diagnostic_only):
        raise ValueError("Online updates require review and private memory")
    if a.limit is not None and a.limit < 1:
        raise ValueError("Limit must be positive")
    path = a.data / "evidence.jsonl"
    records = sorted(rows(path), key=lambda r: r["id"])
    if a.ids:
        records = [x for x in records if x["id"] in a.ids]
        if len(records) != len(a.ids):
            raise ValueError("Use unique IDs present in evidence")
    if a.limit:
        records = records[:a.limit]
    if not records:
        raise ValueError("Empty evidence")
    a.out.mkdir(parents=True, exist_ok=False)
    save(a.out / "settings.json", {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                                   "evidence_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    archive = Archive(a.out / "cases.json" if a.online else None, a.encoder)
    engine = Rules() if a.engine == "rules" else LocalLLM(a.base, a.adapters, a.shared, a.seed)
    tree = Tree(engine, a.votes, a.rounds, not a.no_public, not a.no_private, archive,
                a.online, a.diagnostic_only, a.threshold)
    predictions = []
    with (a.out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            result = tree.run(rec)
            if hasattr(engine, "calls"):
                result["calls"], engine.calls = engine.calls, []
            f.write(dumps(result) + "\n")
            f.flush()
            predictions.append(result)
            if a.engine == "llm":
                print(rec["id"], result["status"], result["faults"], result["nodes"],
                      result["mitigation"], result["seconds"], flush=True)
    labels = read(a.data / "labels.json")
    if a.ids or a.limit:
        chosen = {p["id"] for p in predictions}
        labels = [r for r in labels if r["id"] in chosen]
    result = score(labels, predictions)
    save(a.out / "metrics.json", result)
    print(dumps(result))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["rules", "llm"], required=True)
    parser.add_argument("--base", type=Path, default=Path("../llama8").resolve())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--adapters", type=Path)
    mode.add_argument("--shared", type=Path)
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--votes", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-private", action="store_true")
    parser.add_argument("--no-public", action="store_true")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--diagnostic-only", action="store_true")
    replay(parser.parse_args())
