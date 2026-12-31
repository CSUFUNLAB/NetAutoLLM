"""Read-only import of the Wi-Fi captures. Keep evidence and weak labels separate."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

RUN = re.compile(r"data_((?:[a-z]+_node_\d+_)+)(\d+)$")
LINK = re.compile(r"(\d+)_(\d+)_(\d+)\.csv$")
FIELDS = {"bits_per_second": ("kbps", .001), "lost_percent": ("loss", 1),
          "jitter_ms": ("jitter", 1), "rtt": ("rtt", .001),
          "retransmits": ("retry", 1), "packets": ("packets", 1)}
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


def number(value):
    try:
        n = float(value)
        if math.isfinite(n):
            return n
    except (ValueError, TypeError):
        pass
    return None


def parse_name(name):
    m = RUN.fullmatch(name)
    if not m:
        raise ValueError(name)
    pairs = [(k, int(v)) for k, v in re.findall(r"([a-z]+)_node_(\d+)", m[1])]
    if pairs == [("normal", 0)]:
        return [], []
    if any(k not in FAULTS or v <= 0 for k, v in pairs):
        raise ValueError(name)
    return sorted(set(k for k, _ in pairs)), sorted(set(v for _, v in pairs))


def raw_rows(path, stats):
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
        if path.suffix == ".csv":
            yield from csv.DictReader(f)
            return
        # The legacy iperf files contain concatenated JSON objects, one per test.
        raw = f.read()
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(raw):
        if raw[pos].isspace():
            pos += 1
            continue
        try:
            obj, pos = decoder.raw_decode(raw, pos)
        except ValueError:
            stats["json_fragments_skipped"] += 1
            nxt = re.search(r'\{\s*"start"\s*:\s*\{', raw[pos + 1:])
            if nxt is None:
                break
            pos += nxt.start() + 1
            continue
        stats["iperf_sessions"] += 1
        epoch = obj.get("start", {}).get("timestamp", {}).get("timesecs")
        for item in obj.get("intervals", []):
            streams = item.get("streams", [])
            rec = streams[0] if len(streams) == 1 else item.get("sum", {})
            yield {**rec, "timesecs": epoch}


def intervals(path, stats):
    """timesecs is often the same epoch on every row. start is a relative offset."""
    seen = set()
    for row in raw_rows(path, stats):
        start, epoch = number(row.get("start")), number(row.get("timesecs"))
        if start is None or epoch is None or str(row.get("omitted", "")).lower() in {"true", "1"}:
            stats["ignored_rows"] += 1
            continue
        key = (epoch, start, row.get("end"))
        if key in seen:
            stats["duplicate_intervals"] += 1
            continue
        seen.add(key)
        values = {}
        for col, (field, scale) in FIELDS.items():
            val = number(row.get(col))
            if val is not None and val >= 0:
                values[field] = val * scale
        if values:
            stats["intervals"] += 1
            yield epoch + start, values


def add_logs(node, metrics, stats):
    def lines(name):
        path = node / name
        if path.is_file():
            stats[name] += 1
            return path.read_text(encoding="utf-8", errors="replace").splitlines()
        return []
    for line in lines("top_record.txt"):
        m = re.search(r"([\d.]+)\s+id\b", line)
        if m and number(m[1]) is not None:
            metrics["cpu"].append(100 - float(m[1]))
    for line in lines("nmcli_list.txt"):
        m = re.search(r"\*\s+.+?Mbit/s\s+(\d+)", line)
        if m:
            metrics["signal"].append(int(m[1]))
    for path in node.glob("*.pcap_Flow.csv"):
        stats["flow_files"] += 1
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                duration = number(row.get("Flow Duration"))
                a, b = number(row.get("Tot Fwd Pkts")), number(row.get("Tot Bwd Pkts"))
                if duration and duration >= 1e6 and a is not None and b is not None:
                    metrics["pps"].append((a + b) * 1e6 / duration)


def summary(values):
    """Robust levels, extremes and changes over ordered nonempty bins."""
    out = {}
    for key, data in values.items():
        if not data:
            continue
        if key == "kbps":
            mid = median(data)
            out["kbps"] = mid
            out["zero_pct"] = 100 * sum(v < 1 for v in data) / len(data)
            out["peak_ratio"] = max(data) / max(mid, 1)
            out["tail_ratio"] = mean(data[-3:]) / max(mean(data[:3]), 1)
        elif key == "signal":
            out["signal_min"] = min(data)
        elif key != "packets":
            out[key + "_max"] = max(data)
    return {k: round(v, 2) for k, v in sorted(out.items())}


def timing(times, seconds):
    """Missing observations are not zero bandwidth. Align to the typical end across nodes."""
    stamps = defaultdict(list)
    for node, ts in times:
        stamps[node].append(ts)
    if not stamps:
        return {}
    typical_end = median(max(v) for v in stamps.values())
    result = {}
    for i, v in stamps.items():
        span_bins = (max(v) - min(v)) // seconds + 1
        result[str(i)] = {"early_end_s": max(0, typical_end - max(v)),
                          "gap_pct": round(100*(1 - len(set(v))/span_bins), 2)}
    return result


def capture(path, seconds, stats):
    metrics = defaultdict(lambda: defaultdict(list))
    windows, edges, files = [], set(), []
    for node in sorted(path.glob("node_*")):
        if not node.is_dir() or not re.fullmatch(r"node_\d+", node.name):
            continue
        i = int(node.name[5:])
        add_logs(node, metrics[i], stats)
        for f in sorted(node.iterdir()):
            if f.suffix not in {".csv", ".json"} or not f.is_file():
                continue
            if f.suffix == ".json" and f.with_suffix(".csv").is_file() and f.with_suffix(".csv").stat().st_size:
                continue
            match = LINK.fullmatch(f.with_suffix(".csv").name)
            if not match:
                continue
            bins = defaultdict(lambda: defaultdict(list))
            for ts, values in intervals(f, stats):
                bucket = int(ts // seconds) * seconds
                for k, v in values.items():
                    bins[bucket][k].append(v)
            if not bins:
                continue
            stats["link_" + f.suffix[1:]] += 1
            files.append((i, f.name, hashlib.sha256(f.read_bytes()).hexdigest()))
            a, b = int(match[1]), int(match[2])
            edges.add(tuple(sorted([a, b])))
            for ts, bin_data in sorted(bins.items()):
                rec = {k: round(mean(v), 4) for k, v in bin_data.items()}
                windows.append([i, a, b, ts, rec])
    # Aggregate simultaneously observed links first. Never concatenate link timelines.
    times = defaultdict(lambda: defaultdict(list))
    for i, _, _, ts, rec in windows:
        for k, v in rec.items():
            times[i, ts][k].append(v)
    for (i, _), rec in sorted(times.items()):
        for k, v in rec.items():
            metrics[i][k].append(sum(v) if k in {"kbps", "packets"} else max(v))
    nodes = {str(i): summary(v) for i, v in sorted(metrics.items()) if v}
    for key, time_info in timing(times, seconds).items():
        nodes[key].update(time_info)
        # Preserve the original value in windows.jsonl. Mark implausible spikes for review.
        if nodes[key].get("jitter_max", 0) > 1000 * seconds:
            nodes[key]["check_jitter"] = True
            stats["nodes_with_jitter_over_window"] += 1
    evidence = {"nodes": nodes, "edges": sorted(edges)}
    fingerprint = hashlib.sha256(dumps(files).encode()).hexdigest()[:16]
    return fingerprint, evidence, windows


def legacy_audit(path):
    data = read(path)
    groups = defaultdict(list)
    for x in data:
        for chat in x["conversations"]:
            groups[x["role"]].append((chat["user_input"], chat["assistant_response"]))
    return {k: {"records": len(v), "inputs": len(set(a for a, _ in v)),
                "answers": len(set(b for _, b in v)), "distinct_pairs": len(set(v))}
            for k, v in groups.items()}


def prepare(data, out, seconds=10, legacy=None):
    if seconds <= 0:
        raise ValueError("window must be positive")
    out.mkdir(parents=True, exist_ok=True)
    stats, by_type, skipped, seen, labels = Counter(), Counter(), [], {}, []
    cases = sorted((p for p in data.rglob("data_*_node_*") if p.is_dir() and RUN.fullmatch(p.name)),
                   key=lambda p: (len(p.parts), str(p)))
    if not cases:
        raise ValueError(f"No capture directories under {data}")
    with (out / "evidence.jsonl").open("w", encoding="utf-8") as ef, \
            (out / "windows.jsonl").open("w", encoding="utf-8") as wf:
        for path in cases:
            rel = str(path.relative_to(data))
            faults, roots = parse_name(path.name)
            ident, features, windows = capture(path, seconds, stats)
            if not windows:
                skipped.append([rel, "no usable link intervals"])
                continue
            if ident in seen:
                if seen[ident][1:] != (faults, roots):
                    raise ValueError(f"Conflicting labels for duplicate {rel} vs {seen[ident][0]}")
                skipped.append([rel, "duplicate of " + seen[ident][0]])
                continue
            seen[ident] = (rel, faults, roots)
            missing = sorted(set(roots) - set(map(int, features["nodes"])))
            labels.append({"id": ident, "source": rel, "faults": faults, "roots": roots,
                           "missing_roots": missing, "n_nodes": len(features["nodes"]),
                           "n_bins": len(windows), "label_source": "directory"})
            ef.write(dumps({"id": ident, **features}) + "\n")
            for win in windows:
                wf.write(dumps([ident] + win) + "\n")
            by_type["+".join(faults) or "normal"] += 1
    report = {"directories": len(cases), "captures": len(labels), "scenarios": dict(by_type),
              "skipped": skipped, "window_s": seconds, "scanned": dict(stats),
              "node_counts": dict(Counter(x["n_nodes"] for x in labels)),
              "missing_root_cases": sum(bool(x["missing_roots"]) for x in labels)}
    if legacy:
        report["legacy"] = legacy_audit(legacy)
    save(out / "labels.json", labels)
    save(out / "audit.json", report)
    if not labels:
        raise ValueError("No valid captures")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("work"))
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--window", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.out, args.window, args.legacy),
                     indent=2, ensure_ascii=False))
