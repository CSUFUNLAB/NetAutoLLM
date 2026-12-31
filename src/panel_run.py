import argparse
from pathlib import Path
from statistics import mean

from data import dataset, dumps, read, save
from memory import Archive, role_indexes
from metrics import score
from model import Classifier
from panel import FACTORIAL, MIN_PROB, OPTIONS, Review, SEEDS, TEMPERATURE


def predict(model, encoder, events, folder, factorial):
    indexes = role_indexes(encoder)
    modes = [*FACTORIAL, "v3"] if factorial else ["v3"]
    trials = {m: {s: [] for s in SEEDS} for m in modes}
    for i, event in enumerate(events):
        review = Review(model, indexes, event)
        for mode in modes:
            for seed, k, rounds in review.predict(mode, i):
                trials[mode][seed].append([event["id"], k, rounds])
    for mode, sweep in trials.items():
        save(folder / mode / "seeds.json", sweep)
    return trials


def evaluate(labels, trials, folder):
    classes = [faults for faults, _ in OPTIONS]
    gold = {x["id"]: classes.index(tuple(sorted(x["faults"]))) for x in labels}
    results = {}
    for mode, sweep in trials.items():
        matrix = [[0] * (len(classes)+1) for _ in classes]
        predictions = []
        for key, k, rounds in sweep[SEEDS[0]]:
            matrix[gold[key]][len(classes) if k is None else k] += 1
            predictions.append(dict(id=key, status="abstain" if k is None else "ok",
                                    faults=classes[k] if k is not None else [], nodes=[], rounds=rounds))
        stats = score(labels, predictions)
        counts = [sum(gold[key] == k for key, k, _ in trial) for trial in sweep.values()]
        results[mode] = dict(accuracy=counts[0]/len(gold), seed_counts=counts,
            mean_accuracy=mean(counts)/len(gold), correct=counts[0],
            abstained=sum(r[-1] for r in matrix), confusion_with_abstain=matrix,
            macro_recall=mean(r[j]/sum(r) for j, r in enumerate(matrix) if sum(r)),
            detection=stats["detection"], diagnosis=stats["diagnosis"])
        with (folder / mode / "predictions.jsonl").open("x", encoding="utf8") as f:
            for row in predictions:
                f.write(dumps(row) + "\n")
        print(mode, counts, "abstained", results[mode]["abstained"])
    save(folder / "comparison.json", dict(results=results, classes=[v for _, v in OPTIONS],
         seeds=SEEDS, threshold=MIN_PROB, temperature=TEMPERATURE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--factorial", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    events = dataset(args.data)
    args.out.mkdir(parents=True, mode=0o700)
    trials = predict(Classifier(args.base), Archive(encoder=args.encoder), events, args.out, args.factorial)
    evaluate(read(args.data / "labels.json"), trials, args.out)
