"""Frozen-model diagnostic comparison. Use all five letter rotations, just as in closed_set."""
import argparse
import hashlib
from pathlib import Path
import symptoms

from closed_set import BALANCED, LETTERS, OPTIONS, decide, evaluate
from prepare import dumps, read, rows, save


GUIDE = (
    "按以下经验区分症状。若同一接收点其余链路仍活跃，一条链路却提前约一分钟或更久结束，"
    "优先考虑应用崩溃。其余情况下，数十毫秒的波动可来自排队，持续增加数百毫秒才是强时延证据。"
    "吞吐高分位达到常态数倍、时延仅小幅变化时应考虑异常流量。"
    "判并发需要两种独立证据，例如吞吐高出一个数量级以上，同时存在持续时延上升或丢包。"
    "若负载、持续时延和断流都没有明显变化则考虑正常。缺测不表示故障。"
)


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


def prompt(profile, order, guided):
    system = "你是无线网络运维诊断专家。每次观测按十秒窗口汇总。"
    if guided:
        system += GUIDE
    question = describe_profile(profile) + "\n根据证据选择最可能的一个场景。仅回答一个英文字母。\n"
    question += "\n".join(f"{letter}. {OPTIONS[i][1]}" for letter, i in zip(LETTERS, order))
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def run(args):
    import torch
    from train import load_base
    if args.batch < 1:
        raise ValueError("batch must be positive")
    src = args.data/"links"/"profiles.jsonl"
    settings = read(args.data/"links"/"source.json")
    if settings["window_s"] != 10 or hashlib.sha256(src.read_bytes()).hexdigest() != settings["profiles_sha256"]:
        raise ValueError("Expected verified ten-second profiles")
    records = list(rows(src))
    if not records or len(records) != settings["events"]:
        raise ValueError("Incomplete input")
    model, tok = load_base(args.base)
    tok.padding_side = "left"
    model.eval()
    codes = [tok.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != len(LETTERS):
        raise ValueError("Expected distinct letter tokens")
    args.out.mkdir(parents=True)
    modes = ("symptoms",) if args.symptoms else ("profile", "guided")
    save(args.out/"settings.json", {**settings, "base": str(args.base.resolve()), "adapters": None,
        "orders": BALANCED, "letters": codes, "batch": args.batch, "modes": modes,
        "guide": None if args.symptoms else GUIDE,
        "tool_sha256": hashlib.sha256(Path(symptoms.__file__).read_bytes()).hexdigest() if args.symptoms else None,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    for mode in modes:
        folder = args.out/mode
        folder.mkdir()
        with (folder/"predictions.jsonl").open("w", encoding="utf8") as f, torch.inference_mode():
            for start in range(0, len(records), args.batch):
                chunk = records[start:start+args.batch]
                texts = [tok.apply_chat_template(
                         symptoms.prompt(rec["profile"], order) if mode == "symptoms"
                         else prompt(rec["profile"], order, mode == "guided"),
                         tokenize=False, add_generation_prompt=True) for rec in chunk for order in BALANCED]
                batch = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
                if batch["input_ids"].shape[1] > model.config.max_position_embeddings:
                    raise ValueError("Context overflow")
                logits = model(**batch, use_cache=False, logits_to_keep=1).logits
                scores = logits[:, -1, [c[0] for c in codes]].float().cpu().tolist()
                for i, rec in enumerate(chunk):
                    ordered = scores[i*len(BALANCED):(i+1)*len(BALANCED)]
                    label, votes = decide(ordered, BALANCED)
                    prediction = {"id": rec["id"], "status": "ok", "faults": list(OPTIONS[label][0]),
                                  "nodes": [], "votes": votes, "logits": ordered}
                    f.write(dumps(prediction)+"\n")
                f.flush()
                if start % (5*args.batch) == 0:
                    print(mode, start + len(chunk), "/", len(records), flush=True)
    # All predictions are fixed before joining labels.
    truth = read(args.data/"labels.json")
    for mode in modes:
        folder = args.out/mode
        result = evaluate(truth, list(rows(folder/"predictions.jsonl")))
        save(folder/"metrics.json", result)
        print(mode, result["correct"], result["macro_recall_5"], result["confusion_actual_by_predicted"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--symptoms", action="store_true", help="Use qualitative link checks only")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
