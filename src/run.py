import argparse
import hashlib
import os
from time import perf_counter
from pathlib import Path

from model import LocalLLM
from memory import Archive
from metrics import score
from netautollm import manage
from data import dumps, read, rows, save


def replay(a):
    if a.online and (a.no_private or a.diagnostic_only):
        raise ValueError("Online updates require review and private memory")
    path = a.data / "evidence.jsonl"
    records = sorted(rows(path), key=lambda r: r["id"])
    if a.event:
        records = [r for r in records if r["id"] == a.event]
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Missing or duplicate capture IDs")
    a.out.mkdir(parents=True, exist_ok=False)
    save(a.out / "settings.json", {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                                   "evidence_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    archive = Archive(a.out / "cases.json" if a.online else None, a.encoder)
    engine = LocalLLM(a.base, a.adapters, a.shared, a.seed)
    predictions = []
    with (a.out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            start = perf_counter()
            result = manage(rec, engine, archive, votes=a.votes, online=a.online,
                            backend=a.backend, lab=a.lab_target, scripts=a.out / "scripts", rounds=a.rounds,
                            public_pool=not a.no_public, private_pool=not a.no_private,
                            threshold=a.threshold, diagnostic_only=a.diagnostic_only)
            result["seconds"] = round(perf_counter() - start, 3)
            f.write(dumps(result) + "\n")
            f.flush()
            predictions.append(result)
    if not (a.data / "labels.json").is_file():
        return
    labels = read(a.data / "labels.json")
    if a.event:
        labels = [r for r in labels if r["id"] == a.event]
    result = score(labels, predictions)
    save(a.out / "metrics.json", result)
    print(dumps(result))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("../llama8").resolve())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--adapters", type=Path)
    mode.add_argument("--shared", type=Path)
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--votes", type=int, default=3)
    parser.add_argument("--backend", choices=("loopback", "netns", "lab"), default="loopback")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-private", action="store_true")
    parser.add_argument("--no-public", action="store_true")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--event", help="Process only this capture ID")
    parser.add_argument("--lab-target", nargs=2, type=int, metavar=("NODE", "UDP_PORT"))
    args = parser.parse_args()
    if args.backend == "lab":
        if not args.event or not args.lab_target or not 1024 <= args.lab_target[1] <= 65535:
            parser.error("lab requires one --event and --lab-target NODE UDP_PORT (1024..65535)")
    elif args.lab_target:
        parser.error("--lab-target requires --backend lab")
    replay(args)
