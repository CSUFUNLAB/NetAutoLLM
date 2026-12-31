"""Per-role, opt-in case memory. Update after a completed replay, without labels."""
import math
import re
from collections import Counter
from pathlib import Path

from prepare import read, save


def signature(evidence):
    """Describe measured symptoms, omitting capture identity, node IDs and predictions."""
    groups = []
    for row in evidence["nodes"].values():
        for k, value in row.items():
            bucket = int(math.log2(1 + max(0, value)))
            groups.append(f"{k}={bucket}")
    return " ".join(sorted(groups))


class Archive:
    def __init__(self, path=None, encoder=None):
        self.path = path
        self.entries = read(path) if path and path.exists() else []
        self.cache = {}
        self.encoder = encoder
        if encoder:
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
            self.model = AutoModel.from_pretrained(encoder, local_files_only=True, use_safetensors=True).eval()

    def vector(self, text):
        if text not in self.cache:
            if self.encoder:
                import torch
                inp = self.tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
                with torch.inference_mode():
                    x = self.model(**inp).last_hidden_state.mean(1)[0]
                    self.cache[text] = dict(enumerate(x.tolist()))
            else:
                self.cache[text] = dict(Counter(text.split()))
        return self.cache[text]

    def nearest(self, role, key):
        x = self.vector(key)
        def norm(a):
            return math.sqrt(sum(v*v for v in a.values()))
        def cosine(y):
            return sum(v*y.get(t, 0.) for t, v in x.items()) / (norm(x)*norm(y) or 1)
        return max(((cosine(self.vector(e["signature"])), i) for i, e in enumerate(self.entries)
                    if e["role"] == role), default=(0., None))

    def lookup(self, role, key):
        if not self.entries:
            return []
        sim, idx = self.nearest(role, key)
        return [self.entries[idx]["case"]] if idx is not None and sim >= .3 else []

    def update(self, role, key, case, scores):
        sim, idx = self.nearest(role, key)
        item = {"role": role, "signature": key, "case": case, "scores": scores}
        action = "keep"
        if sim < .3:
            self.entries.append(item)
            action = "append"
        elif idx is not None and sim > .8 and sum(scores) > sum(self.entries[idx]["scores"]):
            self.entries[idx] = item
            action = "replace"
        if self.path and action != "keep":
            save(self.path, self.entries)
        return {"similarity": round(sim, 4), "action": action}
