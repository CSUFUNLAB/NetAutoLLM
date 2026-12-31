"""Complementary local questions. No five-way ballots or peer votes in this variant."""
import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

from closed_set import OPTIONS
from collaboration import TEMPERATURE, dataset, detailed
from dual_pool import Library
from frozen_roles import Frozen, Replay, choices
from panel import ROLES, VIEWS, offices
from panel_tools import streams
from prepare import read, save
from symptoms import symptoms
from team_run import checksum, write_lines

VARIANTS = {
    "full": (True, True, True),
    "no_notes": (True, True, False),
    "numbers": (False, True, True),
    "flags_only": (True, False, False),
}
QUESTIONS = {
    "continuity": "只核查连接。相对同一接收端其他链路，是否存在明显提前停止（约60秒以上）？",
    "load": "只核查吞吐，评定负载等级。以高分位相对于常态的倍率和绝对值为依据。",
    "quality": "只核查质量。是否存在持续时延上升（约200毫秒以上）或持续丢包（约5%以上）？有其一即可。",
}
LEVELS = {
    "continuity": ["无明显提前停止", "有明显提前停止"],
    "load": ["平稳", "偏高，约3倍以上或至少1000kbps，尚未达到极高",
             "极高，约10倍以上或至少10000kbps"],
    "quality": ["没有持续的时延或丢包问题", "存在持续时延上升或持续丢包"],
}


def combine(p):
    """Factorized symptom probabilities, using V3's fixed scenario definitions."""
    for role in ROLES:
        v = p[role]
        if (len(v) != len(LEVELS[role]) or not math.isclose(sum(v), 1., abs_tol=1e-8)
                or not all(math.isfinite(x) and 0 <= x <= 1 for x in v)):
            raise ValueError("Bad local probabilities")
    online, stopped = p["continuity"]
    usual, raised, extreme = p["load"]
    good, poor = p["quality"]
    return [online * usual * good, stopped, online * (raised + extreme) * good,
            online * (usual + raised) * poor, online * extreme * poor]


def local_prompt(role, flags, profile, fact, note, variant):
    use_flags, use_tools, use_notes = VARIANTS[variant]
    lines = detailed(flags).splitlines()
    own = {"continuity": lines[3], "load": lines[0], "quality": "\n".join(lines[1:3])}
    sys = VIEWS[role] + "只回答本岗位的观测问题。缺测不等于异常。"
    if note and use_notes:
        sys += "参考经验：" + note["note"]
    items = []
    if use_flags:
        items.append(own[role])
    if use_tools:
        items.append(fact.text)
        if role == "load":
            rate, typical = profile["max_p95"], profile["typical"]
            items.append(f"全网最高P95为{rate} kbps，常态为{typical if typical is not None else '缺测'} kbps。")
    return sys, "\n".join(items + [QUESTIONS[role]])


def assess(engine, desks, record, facts, variant):
    profile = record["source"]["profile"]
    flags = symptoms(profile)
    reports = {}
    for role in ROLES:
        fact = facts[role]
        if not fact.measures and (not VARIANTS[variant][0] or
                {"continuity": flags["early"] is None, "load": flags["load"] is None,
                 "quality": flags["loss"] is None and flags["lag"] is None}[role]):
            return dict(id=record["id"], status="abstain", faults=[], nodes=[], reports=reports,
                        reason="insufficient_" + role, **{"class": None})
        note = desks[role].retrieve(fact) if VARIANTS[variant][2] else None
        sys, msg = local_prompt(role, flags, profile, fact, note, variant)
        n = len(LEVELS[role])
        orders = [[(i+j) % n for i in range(n)] for j in range(n)]
        scores, call = choices(engine, "check_" + role, sys, msg, LEVELS[role], orders)
        w = [math.exp((s-max(scores))/TEMPERATURE) for s in scores]
        reports[role] = {"prob": [v/sum(w) for v in w], "call": call,
                         "level": scores.index(max(scores)), "note": note["id"] if note else None}
    probabilities = combine({r: q["prob"] for r, q in reports.items()})
    confident = max(probabilities) >= .5
    top = probabilities.index(max(probabilities))
    return dict(id=record["id"], status="ok" if confident else "abstain", reports=reports,
                faults=list(OPTIONS[top][0]) if confident else [], nodes=[], probabilities=probabilities,
                top=top, **{"class": top if confident else None})


def run(args):
    records, settings = dataset(args.data)
    out = args.out
    out.mkdir(exist_ok=False, parents=True, mode=0o700)
    library = Library(args.encoder)
    if args.replay:
        if read(args.replay/"settings.json")["encoder"]:
            library.encoder.cache = {k: {int(i):x for i,x in v.items()}
                                     for k,v in read(args.replay/"vectors.json").items()}
        handle = nullcontext(Replay(args.replay/"calls.jsonl"))
    elif args.server:
        from panel_local import LocalModel
        handle = LocalModel(args.server, args.base, out)
    else:
        handle = nullcontext(Frozen(args.base, out))
    src = Path(__file__).parent
    inputs = [src / (m+".py") for m in ["panel_evidence","panel","panel_local","panel_tools",
              "frozen_roles","memory","symptoms","collaboration","closed_set"]]
    inputs += [src / "panel_notes" / (r+".json") for r in ROLES]
    save(out/"settings.json",dict(settings, variants=VARIANTS, temperatures=TEMPERATURE,
         threshold=.5, base=str(args.base.resolve() if args.base else args.replay),
         adapters=None, encoder=str(args.encoder) if args.encoder else None,
         model_sha256=checksum(args.base) if args.server else None,
         runtime_sha256=checksum(args.server) if args.server else None,
         code={p.relative_to(src).as_posix(): checksum(p) for p in inputs}))
    with handle as engine:
        desks = offices(library)
        output = {k: [] for k in VARIANTS}
        for i, record in enumerate(records, 1):
            flow = streams(json.loads(record["source"]["windows"]))
            facts = {r: desks[r].measure(flow) for r in ROLES}
            for mode in VARIANTS:
                output[mode].append(assess(engine, desks, record, facts, mode))
            if i % 10 == 0 or i == len(records):
                print(i, "of",len(records), "batches", len(engine.cache),flush=True)
        for mode in VARIANTS:
            write_lines(out / (mode+".jsonl"), output[mode])
    if not args.replay:
        save(out/"vectors.json",library.encoder.cache)
    save(out/"frozen.json", {p.name: checksum(p) for p in sorted(out.iterdir()) if p.suffix != ".log"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--base", type=Path)
    group.add_argument("--replay", type=Path)
    parser.add_argument("--encoder",type=Path)
    parser.add_argument("--server",type=Path)
    parser.add_argument("--out", required=True,type=Path)
    parser.add_argument("--data",type=Path,default=Path("work"))
    run(parser.parse_args())
