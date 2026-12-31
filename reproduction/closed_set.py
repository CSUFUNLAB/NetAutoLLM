"""Extra zero-shot check: score five letter tokens only, without adapters, tools or examples."""
import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path

from experts import UNITS
from metrics import score
from prepare import dumps, read, rows, save

OPTIONS = [
    ((), "正常"),
    (("appdown",), "应用崩溃"),
    (("traffic",), "异常流量"),
    (("delayloss",), "时延或丢包"),
    (("delayloss", "traffic"), "时延或丢包与异常流量并发"),
]
LETTERS = "ABCDE"
ORDERS = [[0, 1, 2, 3, 4], [3, 4, 0, 1, 2]]
BALANCED = ORDERS + [[(i + shift) % 5 for i in range(5)] for shift in (1, 2, 4)]


def prompt(evidence, order):
    nodes = evidence["nodes"]
    fields = sorted({field for row in nodes.values() for field in row})
    lines = [",".join(["node"] + fields)]
    for node, data in nodes.items():
        lines.append(",".join([node] + [str(data.get(k, "")) for k in fields]))
    question = ("以下是同一次网络采集的节点观测，空白表示缺测。拓扑边为" + dumps(evidence["edges"]) +
                "。\n" + "\n".join(lines) + "\n根据证据选择最可能的一个场景。仅回答一个英文字母。\n" +
                "\n".join(f"{letter}. {OPTIONS[idx][1]}" for letter, idx in zip(LETTERS, order)))
    return [{"role": "system", "content": "你是网络运维诊断专家。" + UNITS},
            {"role": "user", "content": question}]


def decide(ordered_logits, orders=ORDERS):
    # Map the letters back to their class before pooling each presentation.
    if len(ordered_logits) != len(orders):
        raise ValueError("Missing permutation")
    aligned = [[scores[order.index(i)] for i in range(len(OPTIONS))]
               for scores, order in zip(ordered_logits, orders)]
    if not all(math.isfinite(v) for s in aligned for v in s):
        raise ValueError("Invalid logits")
    votes = [s.index(max(s)) for s in aligned]
    sums = [sum(col) for col in zip(*aligned)]
    return sums.index(max(sums)), votes


def evaluate(labels, predictions):
    s = score(labels, predictions)
    gold = {r["id"]: tuple(sorted(r["faults"])) for r in labels}
    possible = [x[0] for x in OPTIONS]
    cm = [[0]*len(OPTIONS) for _ in OPTIONS]
    changed, independent = 0, Counter()
    for p in predictions:
        g = gold[p["id"]]
        cm[possible.index(g)][possible.index(tuple(p["faults"]))] += 1
        changed += len(set(p["votes"])) > 1
        for j, vote in enumerate(p["votes"]):
            independent[j] += possible[vote] == g
    supported = [row[i] / sum(row) for i, row in enumerate(cm) if sum(row)]
    n = len(predictions)
    return {"n": n, "correct": sum(row[i] for i, row in enumerate(cm)),
            "detection": s["detection"], "diagnosis": s["diagnosis"],
            "macro_recall_5": round(sum(supported)/len(supported), 6),
            "option_order_changed_prediction": changed, "correct_per_order": {str(k): v for k, v in independent.items()},
            "classes": [name for _, name in OPTIONS], "confusion_actual_by_predicted": cm}


def run(base, data, out, batch, complete_from=None):
    import torch
    from train import load_base
    if batch < 1:
        raise ValueError("batch must be positive")
    src = data / "evidence.jsonl"
    records = sorted(rows(src), key=lambda x: x["id"])
    prefix = {}
    orders = ORDERS
    if complete_from:
        settings = read(complete_from/"settings.json")
        if (settings["base"] != str(base.resolve()) or settings["orders"] != ORDERS
                or settings["adapters"] is not None
                or settings["evidence_sha256"] != hashlib.sha256(src.read_bytes()).hexdigest()):
            raise ValueError("Preceding run is incompatible")
        prefix = {p["id"]: p["logits"] for p in rows(complete_from/"predictions.jsonl")}
        if set(prefix) != {r["id"] for r in records}:
            raise ValueError("Missing logits for some events")
        orders = BALANCED
    remaining = orders[len(ORDERS):] if complete_from else orders
    model, tok = load_base(base)
    model.eval()
    tok.padding_side = "left"
    codes = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    if not all(len(c) == 1 for c in codes) or len(set(c[0] for c in codes)) != len(LETTERS):
        raise ValueError("Each option must have a distinct single token")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "settings.json", {"base": str(base.resolve()), "adapters": None, "batch": batch,
        "orders": orders, "choice_token_ids": codes, "evidence_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "complete_from": str(complete_from) if complete_from else None,
        "method": "zero-shot five-way, mean letter logits, no localization"})
    results = []
    with (out / "predictions.jsonl").open("w", encoding="utf8") as f, torch.inference_mode():
        for start in range(0, len(records), batch):
            chunk = records[start:start+batch]
            texts = [tok.apply_chat_template(prompt(r, order), tokenize=False, add_generation_prompt=True)
                     for r in chunk for order in remaining]
            inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
            if inputs["input_ids"].shape[1] > model.config.max_position_embeddings:
                raise ValueError("Prompt exceeds context")
            y = model(**inputs, use_cache=False, logits_to_keep=1).logits
            choice = y[:, -1, [c[0] for c in codes]].float().cpu().tolist()
            for i, rec in enumerate(chunk):
                logits = prefix.get(rec["id"], []) + choice[i*len(remaining):(i+1)*len(remaining)]
                label, votes = decide(logits, orders)
                p = {"id": rec["id"], "faults": list(OPTIONS[label][0]), "status": "ok",
                     "nodes": [], "votes": votes, "logits": logits}
                f.write(dumps(p) + "\n")
                results.append(p)
            f.flush()
            if start % (batch * 5) == 0:
                print(len(results), "/", len(records), flush=True)
    # No reference labels read until the final prediction is written.
    metrics = evaluate(read(data/"labels.json"), results)
    save(out / "metrics.json", metrics)
    print(dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("../llama8"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--batch", type=int, default=2, help="Number of events per forward pass")
    parser.add_argument("--complete-from", type=Path, help="Complete a two-order run to all five rotations")
    a = parser.parse_args()
    run(a.base, a.data, a.out, a.batch, a.complete_from)
