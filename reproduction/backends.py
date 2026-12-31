"""Model interfaces have no access to reference labels or source paths."""
import json
from pathlib import Path

from curriculum import proposal
from experts import ROLES
from prepare import read


def decode(text):
    try:
        start = text.index("{")
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return obj if isinstance(obj, dict) else {}
    except ValueError:
        return {}


class LocalLLM:
    def __init__(self, base, adapters=None, shared=None, seed=42):
        import torch
        from peft import PeftModel
        from train import load_base
        if adapters and shared:
            raise ValueError("Select either independent or shared LoRA")
        paths = ({role: adapters / role for role in ROLES} if adapters else
                 {"shared": shared} if shared else {})
        for path in paths.values():
            cfg = read(path / "adapter_config.json")
            if Path(cfg["base_model_name_or_path"]).resolve() != base.resolve():
                raise ValueError(f"Different base checkpoint: {path}. Check --base.")
        model, self.tok = load_base(base)
        for i, (name, path) in enumerate(paths.items()):
            if i == 0:
                model = PeftModel.from_pretrained(model, path, adapter_name=name, local_files_only=True)
            else:
                model.load_adapter(path, adapter_name=name, local_files_only=True)
        self.model = model.eval()
        self.per_role = bool(adapters)
        torch.manual_seed(seed)
        self.calls = []

    def ask(self, role, chat, count=1):
        import torch
        if self.per_role:
            self.model.set_adapter(role)
            self.model.eval()
        ids = self.tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                           return_tensors="pt").to("cuda")
        size = ids.shape[1]
        limit = {"planner": 60, "collector": 175, "analyst": 100, "tester": 120}.get(role, 220)
        if size + limit > self.model.config.max_position_embeddings:
            raise ValueError(f"{role}: prompt would exceed model context")
        kwargs = {"do_sample": True, "temperature": .65, "top_p": .9} if role == "analyst" else {
            "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        with torch.inference_mode():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      num_return_sequences=count, max_new_tokens=limit,
                                      pad_token_id=self.tok.pad_token_id, **kwargs)
        texts = self.tok.batch_decode(out[:, size:], skip_special_tokens=True)
        self.calls.append({"role": role, "input_tokens": size, "generated": texts})
        return [decode(t) for t in texts]


class Rules:
    """Transparent sanity baseline. Never call it to fill in failed model predictions."""
    @staticmethod
    def rank(nodes):
        scored = []
        for key, d in nodes.items():
            signals = {"appdown": max(d.get("zero_pct", 0)/30, (1-d.get("tail_ratio", 1))/.95),
                       "traffic": max(d.get("pps_max", 0)/400, d.get("peak_ratio", 0)/6),
                       "delayloss": max(d.get("loss_max", 0)/15, d.get("rtt_max", 0)/300),
                       "signal": (100-d.get("signal_min", 100))/70, "cpu": d.get("cpu_max", 0)/95}
            for fault, value in signals.items():
                if value >= 1:
                    scored.append((value, fault, int(key)))
        scored.sort(reverse=True)
        return (list(dict.fromkeys(t[1] for t in scored))[:2],
                list(dict.fromkeys(t[2] for t in scored))[:3])

    def ask(self, role, chat, count=1):
        x = json.loads(chat[-1]["content"])
        if role == "planner":
            result = {"tools": x["available"]}
        elif role == "collector":
            _, focus = self.rank(x["nodes"])
            result = {"focus": focus, "summary": f"观测到{len(x['nodes'])}个节点，阈值重点节点{focus}"}
        elif role == "analyst":
            if "nodes" not in x:
                return [{}] * count
            faults, nodes = self.rank(x["nodes"])
            result = {"faults": sorted(faults), "nodes": nodes, "confidence": 1.}
        elif role == "executor":
            result = proposal(x["diagnosis"])
        elif role == "tester":
            result = {"approve": all(x["proposal"].values()), "feedback": "仅核验建议是否包含回退及验收字段"}
        else:
            result = {"case": x.get("report", {}).get("summary", "") + "，建议复核" + str(x["diagnosis"]["faults"]),
                      "scores": [5]*4}
        return [result] * count
