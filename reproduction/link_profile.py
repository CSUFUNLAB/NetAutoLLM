"""Compute episode dynamics using per-link, clock-local windows. Never read the labels."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from prepare import dumps, read, rows, save


def quantile(xs, fraction):
    if not xs:
        return None
    values = sorted(xs)
    pos = fraction * (len(values) - 1)
    index = int(pos)
    return values[index] + (values[min(index+1, len(xs)-1)] - values[index]) * (pos-index)


def aggregate(windows):
    # Key = (recorder, client, server). Only compare timestamps on the same recorder.
    flows = defaultdict(dict)
    for i, a, b, t, measures in windows:
        if i not in (a, b):
            continue
        if t in flows[i, a, b]:
            raise ValueError(f"Repeated bin on link {(i, a, b)}")
        flows[i, a, b][t] = measures
    endings = defaultdict(dict)
    for (i, a, b), points in flows.items():
        if i == b:
            endings[b][a] = max(points)
    out = []
    for (i, a, b), by_time in sorted(flows.items()):
        records = [by_time[t] for t in sorted(by_time)]
        rates = [v["kbps"] for v in records if "kbps" in v]
        item = {"a": a, "b": b, "side": "tx" if i == a else "rx"}
        if len(rates) >= 3:
            item.update(rate50=median(rates), rate95=quantile(rates, .95))
        if i == a:
            # Use a robust change, not an instantaneous maximum or an average with missing RTT=0.
            third = len(records)//3
            if third >= 2:
                rtt = [[v["rtt"] for v in seq if v.get("rtt", 0) > 0]
                       for seq in (records[:third], records[-third:])]
                if all(len(segment) >= 2 for segment in rtt):
                    before, after = (median(segment) for segment in rtt)
                    item.update(rtt_before=before, rtt_after=after, rtt_gain=after-before)
        if i == b:
            peers = [t for sender, t in endings[b].items() if sender != a]
            if len(peers) >= 2 and len(records) >= 3:
                item["early"] = max(0, median(peers)-max(by_time))
            loss = [v["loss"] for v in records if 0 <= v.get("loss", -1) <= 100]
            if len(loss) >= 3:
                item["loss50"] = median(loss)
        out.append(item)
    return out


def describe(items):
    def peak(field):
        return max((x[field] for x in items if field in x), default=None)
    def by(field):
        return [v[field] for v in items if field in v and v["side"] == "tx"]
    client_rates = by("rate50")
    strongest = max((v for v in items if "rtt_gain" in v),
                    key=lambda x: x["rtt_gain"], default={})
    values = {"early": peak("early"), "rtt_gain": strongest.get("rtt_gain"),
              "rtt_before": strongest.get("rtt_before"), "rtt_after": strongest.get("rtt_after"),
              "max_p95": peak("rate95"), "typical": median(client_rates) if client_rates else None,
              "max_p50": peak("rate50"), "loss": peak("loss50")}
    return {k: round(v, 2) if v is not None else None for k, v in values.items()}


def build(folder, out):
    path = folder / "windows.jsonl"
    if not path.exists():
        path = folder / "windows.jsonl.gz"
    data = defaultdict(list)
    digest = hashlib.sha256()
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        for line in f:
            digest.update(line)
            ident, *record = json.loads(line)
            data[ident].append(record)
    original = [r["id"] for r in rows(folder/"evidence.jsonl")]
    if len(original) != len(set(original)) or set(data) != set(original):
        raise ValueError("Window and evidence IDs disagree")
    out.mkdir(parents=True, exist_ok=False)
    with (out/"profiles.jsonl").open("w", encoding="utf-8", newline="\n") as fp:
        for ident in sorted(data):
            measurements = aggregate(data[ident])
            fp.write(dumps({"id": ident, "profile": describe(measurements)}) + "\n")
    save(out/"source.json", {"windows_sha256": digest.hexdigest(), "events": len(data),
                             "window_s": read(folder/"audit.json")["window_s"],
                             "profiles_sha256": hashlib.sha256((out/"profiles.jsonl").read_bytes()).hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("work/links"))
    args = parser.parse_args()
    build(args.data, args.out)
