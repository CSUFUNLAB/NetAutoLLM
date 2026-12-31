"""Compare a predetermined prompt subset to serial, no-prefix-cache local evaluations."""
import argparse
import math
from pathlib import Path

from closed_set import BALANCED
from frozen_roles import permute_scores
from panel_local import LocalModel
from prepare import rows, read, save
from team_run import checksum


class Serial(LocalModel):
    def post(self, path, data=None):
        if path != "/completion":
            return super().post(path, data)
        replies = []
        for index, prompt in enumerate(data["prompt"]):
            answer = super().post(path, dict(data, prompt=prompt, cache_prompt=False))
            replies.append(dict(answer, index=index))
        return replies


def top(values):
    n = len(values[0])
    order = BALANCED if n == 5 else [[(i+j)%n for i in range(n)] for j in range(n)]
    s = permute_scores(values, order)
    return s.index(max(s)), s


def main(args):
    args.out.mkdir(exist_ok=False)
    selected = []
    for folder in (args.panel, args.evidence):
        settings = read(folder/"settings.json")
        if checksum(args.base) != settings["model_sha256"] or checksum(args.server) != settings["runtime_sha256"]:
            raise ValueError("Runtime changed")
        calls = list(rows(folder/"calls.jsonl"))
        for role in sorted(set(c["role"] for c in calls)):
            if not role.startswith(("analyst_", "check_")):
                continue
            matched = [c for c in calls if c["role"] == role]
            selected.extend(matched[i] for i in (0, len(matched)//2, -1))
    checks = []
    with Serial(args.server,args.base,args.out) as engine:
        for old in selected:
            new, key = engine.forward(old["role"],old["prompts"],old["width"])
            if key != old["key"]:
                raise ValueError("Prompt changed")
            before, b = top(old["value"])
            after, a = top(new)
            checks.append(dict(key=key,role=old["role"],original=before,serial=after,
                 max_abs_difference=max(abs(x-y) for x,y in zip(b,a))))
    summary = {"n":len(checks),"same_top":sum(x["original"]==x["serial"] for x in checks),
               "checks":checks}
    print("top matches",summary["same_top"],"of",summary["n"])
    save(args.out/"summary.json",summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("panel","evidence","base","server","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    main(parser.parse_args())
