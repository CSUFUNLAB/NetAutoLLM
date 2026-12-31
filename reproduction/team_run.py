"""Freeze predictions for all variants and seeds before launching scoring or retrospective."""
import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

from collaboration import MODES, SEEDS, TEMPERATURE, MIN_PROB, Team, dataset
from closed_set import BALANCED
from dual_pool import Library
from frozen_roles import Frozen, Replay
from prepare import dumps, read, save


def write_lines(path, records):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(dumps(record) + "\n")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    from focused_team import FOCUSED, FocusedTeam
    modes = FOCUSED if args.focused else MODES
    records, settings = dataset(args.data)
    args.out.mkdir(exist_ok=False, parents=True, mode=0o700)
    if args.replay:
        if args.encoder or args.history:
            raise ValueError("Use original lookup vectors and a clean history for CPU replay")
        engine = Replay(args.replay / "calls.jsonl")
        library = Library()
        library.encoder.cache = {k: {int(i): x for i, x in v.items()}
                                 for k, v in read(args.replay / "vectors.json").items()}
    else:
        library = Library(args.encoder, args.history)
        engine = Frozen(args.base, args.out)
    scripts = ["team_run", "dual_pool", "frozen_roles", "collaboration", "link_profile",
               "experts", "symptoms", "diagnose_links", "closed_set", "memory", "train"]
    if args.focused:
        scripts.append("focused_team")
    save(args.out / "settings.json", dict(settings, base=str(args.base.resolve() if args.base else args.replay), adapters=None,
        encoder=str(args.encoder), history=str(args.history), seeds=SEEDS, temperature=TEMPERATURE,
        min_probability=MIN_PROB, orders=BALANCED, focused=args.focused, modes={k: asdict(m) for k, m in modes.items()},
        inputs_sha256=checksum(args.data / "evidence.jsonl"),
        code={k: checksum(Path(__file__).with_name(k + ".py")) for k in scripts}))
    for name, mode in modes.items():
        dest = args.out / name
        dest.mkdir()
        main = []
        sweep = {str(seed): [] for seed in SEEDS}
        for seq, record in enumerate(records):
            team = (FocusedTeam(engine, library, mode, record, seq, name) if args.focused else
                    Team(engine, library, mode, record, seq))
            for seed in SEEDS:
                result = team.run(seed)
                if seed == SEEDS[0]:
                    main.append(result)
                sweep[str(seed)].append([record["id"], result["class"], len(result["attempts"])])
            if seq % 15 == 14:
                print(name, seq+1, "unique prompt batches", len(engine.cache), flush=True)
        write_lines(dest / "predictions.jsonl", main)
        save(dest / "seeds.json", sweep)
    if not args.replay:
        save(args.out / "vectors.json", library.encoder.cache)
    save(args.out / "frozen.json", {str(p.relative_to(args.out)): checksum(p)
         for p in sorted(args.out.rglob("*")) if p.is_file()})
    print("all decisions frozen", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base", type=Path)
    source.add_argument("--replay", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--focused", action="store_true", help="Use scenario-specific context and extra controls")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
