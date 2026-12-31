"""Constrained answers for decisions, free text for draft plans. One frozen HF model."""
import hashlib
import json
import math
from statistics import mean

from closed_set import LETTERS
from prepare import dumps


def permute_scores(logits, orders):
    n = len(orders[0])
    if len(logits) != len(orders) or not all(sorted(o) == list(range(n)) for o in orders):
        raise ValueError("Incomplete option rotation")
    if any(len(row) != n or not all(map(math.isfinite, row)) for row in logits):
        raise ValueError("Invalid logits")
    return [mean(row[order.index(i)] for row, order in zip(logits, orders)) for i in range(n)]


class Frozen:
    def __init__(self, path, destination):
        from train import load_base
        self.model, self.tok = load_base(path)
        self.tok.padding_side = "left"
        self.model.eval()
        self.cache = {}
        self.path = destination / "calls.jsonl"
        self.codes = []
        for token in "ABCDEFGHIJK":
            ids = self.tok.encode(token, add_special_tokens=False)
            if len(ids) != 1 or ids[0] in self.codes:
                raise ValueError("Need unambiguous single-letter tokens")
            self.codes.append(ids[0])

    def forward(self, role, prompts, width):
        import torch
        key = hashlib.sha256(dumps([role, prompts, width]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key], key
        texts = [self.tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        inputs = self.tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        start = inputs["input_ids"].shape[1]
        if start + (144 if not width else 1) > self.model.config.max_position_embeddings:
            raise ValueError("Context overflow")
        with torch.inference_mode():
            if width:
                scores = self.model(**inputs, use_cache=False, logits_to_keep=1).logits
                value = scores[:, -1, self.codes[:width]].float().cpu().tolist()
            else:
                tokens = self.model.generate(**inputs, max_new_tokens=144, do_sample=False,
                    pad_token_id=self.tok.pad_token_id, top_p=1., temperature=1.)
                value = self.tok.decode(tokens[0, start:], skip_special_tokens=True).strip()
        self.cache[key] = value
        with self.path.open("a", encoding="utf-8") as f:
            f.write(dumps({"key": key, "role": role, "prompts": prompts,
                           "width": width, "value": value}) + "\n")
        return value, key


class Replay:
    """CPU replay from exact prompts + logits. A cache miss always fails."""
    def __init__(self, path):
        with path.open(encoding="utf8") as f:
            self.cache = {r["key"]: r["value"] for r in map(json.loads, f)}
    def forward(self, role, prompts, width):
        key = hashlib.sha256(dumps([role, prompts, width]).encode()).hexdigest()
        return self.cache[key], key


def choices(engine, role, system, question, answers, orders=None):
    n = len(answers)
    orders = orders or [list(range(n)), list(reversed(range(n)))]
    if not 2 <= n <= 11:
        raise ValueError("Expected 2 to 11 choices")
    letters = (LETTERS + "FGHIJK")[:n]
    prompts = []
    for ordering in orders:
        opts = "\n".join(f"{ch}. {answers[i]}" for ch, i in zip(letters, ordering))
        prompts.append([{"role": "system", "content": system},
                        {"role": "user", "content": question + "只答一个选项字母。\n" + opts}])
    raw, key = engine.forward(role, prompts, n)
    return permute_scores(raw, orders), key
