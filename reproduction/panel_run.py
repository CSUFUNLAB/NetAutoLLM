"""Inference only. Independent desks, common-random-number controls, no evaluation labels."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from closed_set import BALANCED
from collaboration import SEEDS, MIN_PROB, TEMPERATURE, dataset
from dual_pool import Library
from focused_team import FocusedTeam
from collaboration import Mode
from frozen_roles import Frozen, Replay
from panel import FACTORIAL, MODES, ROLES, Panel, offices
from prepare import read, save
from team_run import checksum, write_lines


def run(args, engine, work, records, settings):
    roles = Library(args.encoder)
    if args.replay and read(args.replay / "settings.json")["encoder"] is not None:
        roles.encoder.cache = {k: {int(i): x for i, x in v.items()}
                               for k, v in read(args.replay / "vectors.json").items()}
    desks = offices(roles)
    factorial = (read(args.replay/"settings.json").get("factorial", False)
                 if args.replay else getattr(args, "factorial", False))
    design = FACTORIAL if factorial else MODES
    variants = [*FACTORIAL, "v3"] if factorial else ["full", "no_notes", "angles", "common", "v3"]
    modes = {k: asdict(v) for k, v in design.items()}
    modes["v3"] = {"focused": True}
    src = Path(__file__).parent
    scripts = ["panel", "panel_tools", "panel_run", "dual_pool", "memory", "collaboration",
               "focused_team", "link_profile", "symptoms", "diagnose_links", "frozen_roles", "closed_set"]
    if args.server:
        scripts.append("panel_local")
    files = [src/(m + ".py") for m in scripts] + [src / "panel_notes" / (r + ".json") for r in ROLES]
    metadata = dict(settings, base=str(args.base.resolve() if args.base else args.replay),
        adapters=None, encoder=str(args.encoder) if args.encoder else None,
        backend="replay" if args.replay else "gguf" if args.server else "transformers",
        seeds=SEEDS, temperature=TEMPERATURE, min_probability=MIN_PROB, orders=BALANCED, modes=modes,
        roles=ROLES, factorial=factorial, inputs_sha256=checksum(args.data / "evidence.jsonl"),
        code={f.relative_to(src).as_posix(): checksum(f) for f in files})
    if args.server:
        metadata.update(model_sha256=checksum(args.base), runtime_sha256=checksum(args.server))
    save(work / "settings.json", metadata)
    for name in variants:
        names = ("full", "no_recheck", "greedy") if name == "full" else (name,)
        main = {n: [] for n in names}
        sweep = {n: {str(seed): [] for seed in SEEDS} for n in names}
        for j, record in enumerate(records):
            team = (FocusedTeam(engine, roles, Mode(), record, j, "full") if name == "v3"
                    else Panel(engine, roles, record, j, desks, design[name]))
            for n in names:
                for seed in SEEDS:
                    item = team.run(seed) if name == "v3" else team.run(seed, design[n])
                    if seed == SEEDS[0]:
                        main[n].append(item)
                    sweep[n][str(seed)].append([item["id"], item["class"], len(item["attempts"])])
            if (j+1) % 10 == 0 or j+1 == len(records):
                print(name, j+1, "of", len(records), "prompt batches", len(engine.cache), flush=True)
        for n in names:
            dest = work / n
            dest.mkdir()
            write_lines(dest / "predictions.jsonl", main[n])
            save(dest / "seeds.json", sweep[n])
    if not args.replay:
        save(work / "vectors.json", roles.encoder.cache)
    save(work / "frozen.json", {str(p.relative_to(work).as_posix()): checksum(p)
         for p in sorted(work.rglob("*")) if p.is_file() and p.suffix != ".log"})
    print("predictions sealed", flush=True)


def main(args):
    records, settings = dataset(args.data)
    if args.replay and (args.encoder or args.server):
        raise ValueError("Replay uses the saved search vectors and logits")
    if args.limit:
        if args.limit < 1:
            raise ValueError("Bad limit")
        records = records[:args.limit]
        settings["events"] = len(records)
    args.out.mkdir(exist_ok=False, parents=True, mode=0o700)
    if args.replay:
        handle = nullcontext(Replay(args.replay / "calls.jsonl"))
    elif args.server:
        from panel_local import LocalModel
        handle = LocalModel(args.server, args.base, args.out)
    else:
        handle = nullcontext(Frozen(args.base, args.out))
    with handle as engine:
        run(args, engine, args.out, records, settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--base", type=Path)
    src.add_argument("--replay", type=Path)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--factorial", action="store_true",
                        help="Cross common/specialist instructions and shared/isolated evidence, plus V3")
    parser.add_argument("--server", type=Path, help="Optional local llama-server executable for GGUF")
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="For smoke tests only; full scoring requires all events")
    main(parser.parse_args())
