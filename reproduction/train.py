"""Single-GPU, response-only LoRA SFT. One immutable backbone, independent adapters."""
import argparse
import hashlib
import math
import os
import random
import time
from pathlib import Path

from experts import ROLES
from prepare import dumps, rows, save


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


def load_base(path, training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a bf16 GPU via CUDA_VISIBLE_DEVICES")
    if torch.cuda.mem_get_info()[0] < 24 * 2**30:
        raise RuntimeError("Less than 24 GiB available. Select a less busy GPU.")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": 0}, use_safetensors=True, attn_implementation="sdpa")
    if training:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tok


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
    import peft
    from peft import LoraConfig, get_peft_model

    if min(a.batch, a.accum, a.epochs, a.rank, a.limit) <= 0 or a.max_steps < 0 or a.lr <= 0:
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
    config = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
              "versions": [torch.__version__, transformers.__version__, peft.__version__],
              "sha256": hashlib.sha256(a.corpus.read_bytes()).hexdigest(),
              "source": sorted({x["source"] for x in examples}), "results": {}}
    a.out.mkdir(parents=True)
    save(a.out / "run.json", config)
    for role, (tr, val) in splits.items():
        start = time.monotonic()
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
        if a.max_steps:
            total = min(total, a.max_steps)
        schedule = transformers.get_cosine_schedule_with_warmup(opt, int(total * .1), total)
        torch.cuda.reset_peak_memory_stats()
        losses = []
        model.train()
        for epoch in range(a.epochs):
            rng.shuffle(train)
            for pos in range(0, len(train), a.batch * a.accum):
                part = train[pos:pos + a.batch * a.accum]
                opt.zero_grad(set_to_none=True)
                raw_loss = 0.
                ntok = sum(sum(t != -100 for t in labels) for _, labels in part)
                for batch in batches(part, a.batch, torch, tokenizer.pad_token_id):
                    loss = model(**batch).loss * (batch["labels"].ne(-100).sum() / ntok)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"{role}: nonfinite loss")
                    loss.backward()
                    raw_loss += loss.item()
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                if not losses and norm.item() == 0:
                    raise RuntimeError("No gradient reached the active adapter")
                opt.step()
                schedule.step()
                losses.append(raw_loss)
                if len(losses) % 10 == 0 or len(losses) == total:
                    print(role, len(losses), "/", total, "loss", round(raw_loss, 4), flush=True)
                if len(losses) >= total:
                    break
            if len(losses) >= total:
                break
        opt.zero_grad(set_to_none=True)
        del opt, schedule
        model.eval()
        dev_losses = []
        with torch.inference_mode():
            for batch in batches(dev[:1] if a.max_steps else dev, a.batch, torch, tokenizer.pad_token_id):
                dev_losses.append((model(**batch).loss.item(), batch["labels"].ne(-100).sum().item()))
        val_loss = sum(x * n for x, n in dev_losses) / sum(n for _, n in dev_losses)
        if not math.isfinite(val_loss):
            raise RuntimeError(f"{role}: nonfinite validation loss")
        model.save_pretrained(a.out, selected_adapters=[role], save_embedding_layers=False)
        result = {"train": len(train), "validation": len(dev), "validation_used": 1 if a.max_steps else len(dev),
                  "over_limit": len(tr)+len(val)-len(train)-len(dev), "steps": total, "loss": losses,
                  "validation_loss": val_loss, "trainable": sum(p.numel() for p in params),
                  "adapter_dtype": str(params[0].dtype),
                  "peak_GiB": round(torch.cuda.max_memory_allocated()/2**30, 2),
                  "seconds": round(time.monotonic()-start, 2)}
        config["results"][role] = result
        save(a.out / "run.json", config)
        print(dumps({role: {k: v for k, v in result.items() if k != "loss"}}), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("../llama8").resolve())
    parser.add_argument("--corpus", type=Path, default=Path("synthetic/examples.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roles", nargs="+", choices=list(ROLES))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--limit", type=int, default=3072)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="Smoke test cap per role, validation on one prompt")
    fit(parser.parse_args())
