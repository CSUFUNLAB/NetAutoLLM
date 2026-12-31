"""Audit complementary questions by offline replay; weak labels are only loaded here."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from closed_set import OPTIONS
from panel_evidence import run, VARIANTS
from prepare import read, rows, save
from team_run import checksum
from team_score import summary, verify


def score(folder, panel, data):
    for path, sha in read(folder/"frozen.json").items():
        if checksum(folder/path) != sha:
            raise ValueError("Changed input: "+path)
    settings = read(folder/"settings.json")
    first = verify(panel)
    for k in ("base","model_sha256","runtime_sha256","profiles_sha256","windows_sha256","encoder","adapters"):
        if first.get(k) != settings.get(k):
            raise ValueError("Mismatched control: " + k)
    predictions = {}
    with TemporaryDirectory() as tmp:
        out = Path(tmp)/"replay"
        run(argparse.Namespace(base=None, replay=folder, server=None, encoder=None, data=data, out=out))
        for mode in VARIANTS:
            path = mode+".jsonl"
            predictions[mode] = list(rows(folder/path))
            replay = list(rows(out/path))
            for x,y in zip(replay, predictions[mode]):
                if x["class"] != y["class"] or x["id"] != y["id"] or x.get("top") != y.get("top"):
                    raise ValueError("Decision replay failed")
                for role,old in y["reports"].items():
                    new = x["reports"][role]
                    if any(old[k] != new[k] for k in ("level","call","note")):
                        raise ValueError("Local answer replay failed")
                    if any(abs(a-b)>1e-10 for a,b in zip(old["prob"],new["prob"])):
                        raise ValueError("Local score replay failed")
            if len(replay) != len(predictions[mode]):
                raise ValueError("Incomplete replay")
    labels = read(data/"labels.json")
    reference = {r["id"]:r["class"] for r in rows(panel/"v3/predictions.jsonl")}
    results = {}
    for mode, events in predictions.items():
        stats = summary(labels, events, reference)
        forced = [dict(p, status="ok", faults=list(OPTIONS[p["top"]][0]), **{"class":p["top"]})
                  if "top" in p else p for p in events]
        stats["without_confidence_gate"] = summary(labels, forced, reference)
        results[mode] = stats
        print(mode, stats["correct"],"referred",len(stats["abstained"]),
              "argmax", stats["without_confidence_gate"]["correct"], stats["confusion_with_abstain"])
    results["rule"] = summary(labels, list(rows(panel.parent/"rule-links/predictions.jsonl")), reference)
    output = {"results":results, "reference":"v3", "weak_labels_sha256":checksum(data/"labels.json")}
    path = folder/"comparison.json"
    if path.exists() and read(path) != output:
        raise ValueError("Comparison changed")
    if not path.exists():
        save(path,output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--data", default=Path("work"), type=Path)
    args = parser.parse_args()
    score(args.run, args.panel, args.data)
