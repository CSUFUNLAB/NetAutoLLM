import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

FAULTS = {"appdown", "traffic", "delayloss", "nodedown", "signal", "cpu", "firewall"}


def dumps(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def dataset(folder):
    """Load the V4 snapshot without exposing reference labels to the model."""
    meta = read(folder / "links/source.json")
    path = folder / "links/profiles.jsonl"
    if meta["window_s"] != 10 or hashlib.sha256(path.read_bytes()).hexdigest() != meta["profiles_sha256"]:
        raise ValueError("Expected verified ten-second profiles")
    events = list(rows(path))
    evidence = list(rows(folder / "evidence.jsonl"))
    by_id = {e["id"]: e for e in evidence}
    ids = {e["id"] for e in events}
    if not (len(events) == len(ids) == len(evidence) == meta["events"] and ids == set(by_id)):
        raise ValueError("Inconsistent event IDs")
    windows = defaultdict(list)
    digest = hashlib.sha256()
    with gzip.open(folder / "windows.jsonl.gz", "rb") as f:
        for line in f:
            digest.update(line)
            key, *sample = json.loads(line)
            windows[key].append(sample)
    if digest.hexdigest() != meta["windows_sha256"] or set(windows) != ids:
        raise ValueError("Inconsistent windows")
    for event in events:
        key = event["id"]
        ev = by_id[key]
        event.update(nodes=ev["nodes"], edges=ev["edges"], windows=windows[key])
    return events
