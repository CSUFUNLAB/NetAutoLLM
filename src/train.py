"""Response-only LoRA, one adapter per expert on a shared frozen backbone."""
import argparse
import json
import math
import random
from pathlib import Path

from netautollm import ROLES
from run import load_base


def split(examples, seed):
    groups = sorted({row["group"] for row in examples})
    if len(groups) < 2:
        raise ValueError("Need at least two different prompts per role")
    random.Random(seed).shuffle(groups)
    holdout = set(groups[:max(1, round(len(groups) * .1))])
    return ([x for x in examples if x["group"] not in holdout],
            [x for x in examples if x["group"] in holdout])


def encode(tokenizer, record, limit):
    chat = record["messages"]
    if chat[-1]["role"] != "assistant":
        raise ValueError("Missing assistant target")
    before = tokenizer.apply_chat_template(chat[:-1], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=False)
    if full[:len(before)] != before or len(full) <= len(before):
        raise ValueError("Chat template has no stable assistant prefix")
    if len(full) > limit:
        return None
    return full, [-100] * len(before) + full[len(before):]


def fit(base, corpus, out, seed):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup

    with corpus.open(encoding="utf8") as f:
        examples = list(map(json.loads, f))
    groups = {r: split([x for x in examples if x["role"] == r], seed) for r in ROLES}
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(seed)
    backbone, tokenizer = load_base(base, training=True)
    model = None
    epochs, accumulation = 5, 8
    for role, (train, dev) in groups.items():
        train, dev = [[pair for row in rows if (pair := encode(tokenizer, row, 3072))]
                      for rows in (train, dev)]
        if not train or not dev:
            raise ValueError(f"Empty split after length filtering: {role}")
        config = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=.1,
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                            "up_proj", "down_proj", "gate_proj"])
        if model is None:
            model = get_peft_model(backbone, config, adapter_name=role)
        else:
            model.add_adapter(role, config)
        model.set_adapter(role)
        params = []
        for name, p in model.named_parameters():
            if p.requires_grad:
                if f".{role}." not in name or "lora_" not in name:
                    raise RuntimeError(f"Unexpected trainable parameter: {name}")
                p.data = p.data.float()
                params.append(p)

        def loss(pair):
            ids, labels = (torch.tensor([v], device="cuda") for v in pair)
            return model(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids)).loss

        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.)
        steps = math.ceil(len(train) / accumulation) * epochs
        schedule = get_cosine_schedule_with_warmup(optimizer, int(.1 * steps), steps)
        rng = random.Random(seed)
        model.train()
        for _ in range(epochs):
            rng.shuffle(train)
            for pos in range(0, len(train), accumulation):
                batch = train[pos:pos + accumulation]
                counts = [len(y) - y.count(-100) for _, y in batch]
                optimizer.zero_grad(set_to_none=True)
                for pair, count in zip(batch, counts):
                    (loss(pair) * (count / sum(counts))).backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
        optimizer.zero_grad(set_to_none=True)
        del optimizer, schedule
        model.eval()
        with torch.inference_mode():
            counts = [len(y) - y.count(-100) for _, y in dev]
            val = sum(loss(x).item() * n for x, n in zip(dev, counts)) / sum(counts)
        if not math.isfinite(val):
            raise ValueError("Nonfinite validation loss")
        print(role, val)
        model.save_pretrained(out, selected_adapters=[role], save_embedding_layers=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    fit(**vars(parser.parse_args()))
