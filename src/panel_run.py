import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

from collaboration import SEEDS, TEMPERATURE, MIN_PROB, Team, dataset
from dual_pool import Library
from frozen_roles import Frozen, Replay, BALANCED
from panel import FACTORIAL, Panel, offices
from prepare import dumps, save, read


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    records, meta = dataset(args.data)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    lib = Library(args.encoder)
    if args.replay:
        if args.encoder:
            raise ValueError("Replay uses saved vectors")
        previous = read(args.replay / "settings.json")
        if previous["encoder"]:
            lib.encoder.cache = {k: {int(i): x for i, x in v.items()}
                                 for k, v in read(args.replay / "vectors.json").items()}
        engine = Replay(args.replay / "calls.jsonl")
    else:
        engine = Frozen(args.base, folder)
    desks = offices(lib)
    design = FACTORIAL if args.factorial else {}
    modes = {k: asdict(m) for k, m in design.items()}
    modes["v3"] = {"focused": True}
    meta.update(modes=modes, seeds=SEEDS, temperature=TEMPERATURE, min_probability=MIN_PROB,
                orders=BALANCED, inputs_sha256=checksum(args.data / "evidence.jsonl"),
                base=str(args.base or args.replay), encoder=str(args.encoder) if args.encoder else None,
                factorial=args.factorial, backend="replay" if args.replay else "transformers")
    save(folder / "settings.json", meta)
    for key in modes:
        dest = folder / key
        dest.mkdir()
        sweep = {seed: [] for seed in SEEDS}
        with (dest / "predictions.jsonl").open("x", encoding="utf8") as fp:
            for i, item in enumerate(records):
                team = (Panel(engine, lib, item, i, desks, design[key]) if key in design
                        else Team(engine, lib, item, i))
                for seed in SEEDS:
                    row = team.run(seed)
                    if seed == SEEDS[0]:
                        fp.write(dumps(row) + "\n")
                    sweep[seed].append([row["id"], row["class"], len(row["attempts"])])
        save(dest / "seeds.json", sweep)
        print(key, len(records), flush=True)
    if not args.replay:
        save(folder / "vectors.json", lib.encoder.cache)
    save(folder / "frozen.json", {f.relative_to(folder).as_posix(): checksum(f)
                                  for f in folder.rglob("*") if f.is_file()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--base", type=Path)
    src.add_argument("--replay", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--factorial", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())
