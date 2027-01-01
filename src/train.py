import argparse
import math
import os
import random
from pathlib import Path

from experts import ROLES
from data import rows, save
from model import load_base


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


def batches(data, size, torch, pad):
    for i in range(0, len(data), size):
        part = data[i:i+size]
        width = max(len(x) for x, _ in part)
        def tensor(key, fill):
            return torch.tensor([p[key] + [fill] * (width - len(p[key])) for p in part], device="cuda")
        mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in part], device="cuda")
        yield dict(input_ids=tensor(0, pad), labels=tensor(1, -100), attention_mask=mask)


def fit(a):
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    if min(a.batch, a.accum, a.epochs, a.rank, a.limit) <= 0 or a.lr <= 0:
        raise ValueError("Invalid training arguments")
    if a.out.exists():
        raise FileExistsError(f"Use a new output path, found {a.out}")
    examples = list(rows(a.corpus))
    selected = a.roles or [r for r in ROLES if any(x["role"] == r for x in examples)]
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Choose unique, available roles")
    splits = {role: split([x for x in examples if x["role"] == role], a.seed) for role in selected}
    torch.manual_seed(a.seed)
    base, tokenizer = load_base(a.base, training=True)
    model = None
    a.out.mkdir(parents=True)
    results = {}
    for role, (tr, val) in splits.items():
        rng = random.Random(a.seed)
        def tokenized(data):
            return [item for rec in data if (item := encode(tokenizer, rec, a.limit))]
        train, dev = tokenized(tr), tokenized(val)
        if not train or not dev:
            raise ValueError(f"{role}: train or validation empty. Increase --limit")
        cfg = LoraConfig(task_type="CAUSAL_LM", r=a.rank, lora_alpha=2*a.rank, lora_dropout=.1,
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "up_proj", "down_proj", "gate_proj"])
        if model is None:
            model = get_peft_model(base, cfg, adapter_name=role)
        else:
            model.add_adapter(role, cfg)
        model.set_adapter(role)
        active = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        if not active or not all(f".{role}." in name and "lora_" in name for name, _ in active):
            raise RuntimeError("Unexpected trainable parameters")
        params = [p for _, p in active]
        # PEFT casts the first adapter automatically, but add_adapter can inherit bf16.
        # Keep AdamW state and updates in float32 for every role.
        for param in params:
            if param.dtype != torch.float32:
                param.data = param.data.float()
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.)
        total = math.ceil(len(train) / (a.batch * a.accum)) * a.epochs
        schedule = transformers.get_cosine_schedule_with_warmup(opt, int(total * .1), total)
        step = 0
        model.train()
        for epoch in range(a.epochs):
            rng.shuffle(train)
            for pos in range(0, len(train), a.batch * a.accum):
                part = train[pos:pos + a.batch * a.accum]
                opt.zero_grad(set_to_none=True)
                ntok = sum(sum(t != -100 for t in labels) for _, labels in part)
                for batch in batches(part, a.batch, torch, tokenizer.pad_token_id):
                    loss = model(**batch).loss * (batch["labels"].ne(-100).sum() / ntok)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"{role}: nonfinite loss")
                    loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                if not step and norm.item() == 0:
                    raise RuntimeError("No gradient reached the active adapter")
                opt.step()
                schedule.step()
                step += 1
        opt.zero_grad(set_to_none=True)
        del opt, schedule
        model.eval()
        dev_losses = []
        with torch.inference_mode():
            for batch in batches(dev, a.batch, torch, tokenizer.pad_token_id):
                dev_losses.append((model(**batch).loss.item(), batch["labels"].ne(-100).sum().item()))
        val_loss = sum(x * n for x, n in dev_losses) / sum(n for _, n in dev_losses)
        if not math.isfinite(val_loss):
            raise RuntimeError(f"{role}: nonfinite validation loss")
        model.save_pretrained(a.out, selected_adapters=[role], save_embedding_layers=False)
        results[role] = dict(train=len(train), validation=len(dev), steps=step, validation_loss=val_loss)
        save(a.out / "run.json", results)
        print(role, results[role], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("../llama8").resolve())
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roles", nargs="+", choices=list(ROLES))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--limit", type=int, default=3072)
    parser.add_argument("--seed", type=int, default=42)
    fit(parser.parse_args())
