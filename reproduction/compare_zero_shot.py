"""Recheck the same prompts, disjoint IDs, settings and scores before combining runs."""
import hashlib
from collections import Counter
from pathlib import Path

from closed_set import BALANCED, ORDERS, decide, evaluate, OPTIONS
from metrics import score
from pipeline import vote
from prepare import read, rows, save, FAULTS


def audit(answer, nodes, threshold):
    if vote([answer], nodes, threshold):
        return "valid"
    f, n = answer.get("faults"), answer.get("nodes")
    if not isinstance(f, list) or any(not isinstance(x, str) or x not in FAULTS for x in f):
        return "bad_fault_field"
    if not isinstance(n, list) or any(type(i) is not int or i not in nodes for i in n):
        return "invalid_node"
    if bool(f) != bool(n):
        return "inconsistent_empty_lists"
    return "other_rejected"


def compare():
    source = Path("work/evidence.jsonl")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    nodes = {r["id"]: set(map(int, r["nodes"])) for r in rows(source)}
    lookup = {x["id"]: x for x in read("work/labels.json")}
    table = {"evidence_sha256": digest, "models": {}}
    for model in ("llama", "qwen"):
        results = []
        adapter = "pilot" if model == "llama" else "qwen-pilot"
        for size in (3, 7):
            directory = Path(f"runs/{model}-base{size}")
            params = read(directory / "settings.json")
            previous = read(Path("runs") / adapter / "settings.json")
            assert params["adapters"] is None and params["shared"] is None
            assert params["evidence_sha256"] == digest
            for key in ("base", "seed", "threshold", "votes", "rounds", "engine", "no_private",
                        "no_public", "diagnostic_only", "online", "evidence_sha256"):
                assert params[key] == previous[key], key
            if size == 3:
                assert params["ids"] == previous["ids"]
            pred = list(rows(directory / "predictions.jsonl"))
            assert len(pred) == size and {x["id"] for x in pred} == set(params["ids"])
            assert score([lookup[r["id"]] for r in pred], pred) == read(directory / "metrics.json")
            results += pred
        assert len({r["id"] for r in results}) == 10
        gold = [lookup[r["id"]] for r in results]
        assert set(Counter(tuple(r["faults"]) for r in gold).values()) == {2}
        ids = [r["id"] for r in results]
        assert table.setdefault("ids", ids) == ids
        counts = Counter(audit(a, nodes[r["id"]], params["threshold"]) for r in results
                         for e in r["trace"] if e["role"] == "analyst" for a in e["output"])
        summary = {"strict10": score(gold, results), "vote_audit": dict(counts)}
        old_logits = {}
        for job, orders in (("choice75", ORDERS), ("rotate75", BALANCED)):
            choice = Path(f"runs/{model}-{job}")
            settings = read(choice/"settings.json")
            assert settings["evidence_sha256"] == digest and settings["adapters"] is None
            # The ModelScope directory is a symlink, verified on the server via readlink -f.
            assert settings["base"] == params["base"].replace("Qwen2.5-7B-Instruct", "Qwen2___5-7B-Instruct")
            assert settings["orders"] == orders
            data = list(rows(choice / "predictions.jsonl"))
            for item in data:
                idx, votes = decide(item["logits"], orders)
                assert votes == item["votes"] and list(OPTIONS[idx][0]) == item["faults"]
                if job == "choice75":
                    old_logits[item["id"]] = item["logits"]
                else:
                    assert old_logits[item["id"]] == item["logits"][:2]
            metrics = evaluate(list(lookup.values()), data)
            assert metrics == read(choice / "metrics.json")
            summary[job] = metrics
            summary[job.replace("75", "10")] = evaluate(gold, [r for r in data if r["id"] in ids])
        table["models"][model] = summary
    save(Path("runs/zero-shot.json"), table)
    for name, m in table["models"].items():
        print(name, m["vote_audit"], m["strict10"]["coverage"], m["rotate75"]["correct"],
              m["rotate75"]["macro_recall_5"], m["rotate10"]["correct"])


if __name__ == "__main__":
    compare()
