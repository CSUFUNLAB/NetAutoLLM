import json
from pathlib import Path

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
