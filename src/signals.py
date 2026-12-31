from collections import defaultdict
from dataclasses import dataclass
from statistics import median

ROLES = ("continuity", "load", "quality")


@dataclass(frozen=True)
class Finding:
    role: str
    text: str
    query: str
    measures: dict


def streams(windows):
    result = defaultdict(dict)
    for recorder, sender, receiver, ts, values in windows:
        if recorder not in (sender, receiver) or sender == receiver:
            continue
        flow = result[recorder, sender, receiver]
        if ts in flow:
            raise ValueError("Duplicate window")
        flow[ts] = values
    return result


def quantile(xs, fraction):
    if not xs:
        return None
    values = sorted(xs)
    pos = fraction * (len(values) - 1)
    index = int(pos)
    return values[index] + (values[min(index+1, len(xs)-1)] - values[index]) * (pos-index)


def profile(flows):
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
    return summarize(out)


def summarize(items):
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


def flag(value, threshold):
    return None if value is None else value >= threshold


def symptoms(p):
    # Pilot cutoffs are deliberately exposed. Never use family, ID, day or presence of log files.
    rate = p["max_p95"]
    ratio = rate / p["typical"] if p["typical"] and rate is not None else None
    extreme = flag(ratio, 10) or flag(rate, 10000)
    raised = flag(ratio, 3) or flag(rate, 1000)
    return {"early": flag(p["early"], 60), "lag": flag(p["rtt_gain"], 200),
            "loss": flag(p["loss"], 5),
            "load": None if rate is None else "extreme" if extreme else "raised" if raised else "usual"}


def describe_profile(p):
    def display(k):
        return "缺测" if p[k] is None else str(round(p[k], 1))
    ratio = p["max_p95"]/p["typical"] if p["typical"] and p["max_p95"] is not None else None
    multiplier = "缺测" if ratio is None else f"{ratio:.1f}倍"
    return (f"单链路吞吐常态 {display('typical')} kbps，最高链路的第95百分位为 {display('max_p95')} kbps"
            f"（常态的{multiplier}）。各链路中位吞吐的最大值为 {display('max_p50')} kbps。\n"
            f"往返时延增幅最大的链路，初段中位数 {display('rtt_before')} ms，"
            f"末段中位数 {display('rtt_after')} ms，增量 {display('rtt_gain')} ms。\n"
            f"各接收链路的丢包率中位数最高 {display('loss')}%。"
            f"同一接收端相对其他链路最早停止传输的时间差 {display('early')} 秒。")


def fmt(x, unit=""):
    return "缺测" if x is None else f"{x:.1f}{unit}"


def proportion(items):
    return round(100*sum(items)/len(items), 2) if items else None


def continuity(flows):
    # Time comparisons are made only on one receiver's own clock.
    groups = defaultdict(list)
    for (recorder, _, receiver), samples in flows.items():
        if recorder == receiver and len(samples) >= 3:
            groups[receiver].append(sorted(samples))
    comparisons = []
    for peers in groups.values():
        if len(peers) < 3:
            continue
        for i, times in enumerate(peers):
            ends = [p[-1] for j, p in enumerate(peers)
                    if j != i and p[0] <= times[-1] and times[0] <= p[-1]]
            if len(ends) < 2:
                continue
            lag = max(0, median(ends) - times[-1])
            gap = max(y-x-10 for x, y in zip(times, times[1:]))
            comparisons.append((lag, sum(t >= times[-1]+60 for t in ends), len(ends), max(0, gap)))
    if not comparisons:
        return Finding("continuity", "无同接收端的可比连接。", "insufficient peers for comparison", {})
    early, later, peers, gap = max(comparisons)
    query = ("stream ends early but other peers continue transmitting" if early >= 60 else
             "resumed stream after temporary interruption" if gap >= 30 else
             "connections end together with minor timing offsets")
    return Finding("continuity", f"同接收端最早结束的链路比对照中位数早{early:g}秒，"
                   f"{peers}条对照中{later}条又持续至少60秒，该链路中途最长空窗{gap:g}秒。",
                   query, dict(early=early, later=later, peers=peers, gap=gap))


def load(flows):
    sides = {"tx": [], "rx": []}
    for (recorder, sender, _), samples in flows.items():
        rates = [m["kbps"] for _, m in sorted(samples.items()) if m.get("kbps", -1) >= 0]
        if len(rates) >= 6:
            sides["tx" if recorder == sender else "rx"].append(rates)
    # Compare each flow to other links on the same measurement side. Do not count both ends twice.
    side = "tx" if len(sides["tx"]) >= 2 else "rx"
    rates = sides[side]
    if len(rates) < 2:
        return Finding("load", "同侧可比吞吐记录不足。", "insufficient throughput measurements", {})
    i = max(range(len(rates)), key=lambda j: quantile(rates[j], .95))
    top = rates[i]
    peers = median(median(v) for j, v in enumerate(rates) if j != i)
    third = len(top)//3
    before, after = median(top[:third]), median(top[-third:])
    ratio = quantile(top, .95)/peers if peers else None
    share = proportion([v >= 2*peers for v in top]) if peers else None
    gain = after/before if before else None
    query = ("very large sustained throughput relative to other peers" if ratio and ratio >= 10 else
             "late rise in throughput from earlier baseline" if gain and gain >= 2 else
             "short throughput peak only" if ratio and ratio >= 2 and share < 25 else
             "steady throughput near typical peer levels")
    return Finding("load", f"{'发送' if side == 'tx' else '接收'}侧高分位最大链路的首末段吞吐中位数"
                   f"{before:.0f}→{after:.0f} kbps，P95为其他链路常态的{fmt(ratio,'倍')}，"
                   f"超过同侧常态两倍的窗口占{fmt(share,'%')}。", query,
                   dict(before=before, after=after, peers=peers, ratio=ratio, share=share, gain=gain))


def quality(flows):
    delays, drops = [], []
    for (recorder, sender, receiver), samples in flows.items():
        ordered = [s for _, s in sorted(samples.items())]
        third = len(ordered)//3
        if recorder == sender and third >= 2:
            a, b = [[s["rtt"] for s in part if s.get("rtt", 0) > 0]
                    for part in (ordered[:third], ordered[-third:])]
            if min(len(a), len(b)) >= 2:
                ref = median(a)
                delays.append((median(b)-ref, proportion([v >= ref+200 for v in b])))
        if recorder == receiver:
            losses = [s["loss"] for s in ordered if 0 <= s.get("loss", -1) <= 100]
            if len(losses) >= 3:
                drops.append((median(losses), proportion([v >= 5 for v in losses])))
    gain, slow = max(delays, default=(None, None))
    loss, lost = max(drops, default=(None, None))
    query = ("persistent round trip latency increase in final windows" if gain is not None and gain >= 200 else
             "persistent loss on receiver despite stable or missing latency" if loss is not None and loss >= 5 else
             "brief latency spikes or sporadic packet loss" if slow or lost else
             "stable delay with minimal loss")
    return Finding("quality", f"时延升幅最大的链路首末段中位数差{fmt(gain,'ms')}，末段比首段高至少200ms"
                   f"的窗口占{fmt(slow,'%')}。丢包中位数最高的接收链路为{fmt(loss,'%')}，"
                   f"丢包不低于5%的窗口占{fmt(lost,'%')}。", query,
                   dict(gain=gain, slow=slow, loss=loss, lost=lost) if delays or drops else {})


TOOLS = dict(zip(ROLES, (continuity, load, quality)))
