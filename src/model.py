import json
from functools import lru_cache
from pathlib import Path
from statistics import mean

from data import read
from experts import ROLES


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

    def ask(self, role, chat, count=1):
        import torch
        if self.per_role:
            self.model.set_adapter(role)
            self.model.eval()
        ids = self.tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                           return_tensors="pt").to("cuda")
        size = ids.shape[1]
        limit = {"planner": 60, "collector": 175, "analyst": 100, "tester": 160, "executor": 320}.get(role, 220)
        if size + limit > self.model.config.max_position_embeddings:
            raise ValueError(f"{role}: prompt would exceed model context")
        kwargs = {"do_sample": True, "temperature": .65, "top_p": .9} if role == "analyst" else {
            "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        with torch.inference_mode():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      num_return_sequences=count, max_new_tokens=limit,
                                      pad_token_id=self.tok.pad_token_id, **kwargs)
        texts = self.tok.batch_decode(out[:, size:], skip_special_tokens=True)
        return [decode(t) for t in texts]


LETTERS = "ABCDE"
ORDERS = [[0, 1, 2, 3, 4], [3, 4, 0, 1, 2]]
BALANCED = ORDERS + [[(i + shift) % 5 for i in range(5)] for shift in (1, 2, 4)]


class Classifier:
    """One frozen model. Average option logits after undoing each permutation."""
    def __init__(self, path):
        self.model, self.tok = load_base(path)
        self.model.eval()
        self.tok.padding_side = "left"
        self.codes = []
        for token in LETTERS:
            ids = self.tok.encode(token, add_special_tokens=False)
            if len(ids) != 1 or ids[0] in self.codes:
                raise ValueError("Expected distinct single-letter tokens")
            self.codes.append(ids[0])

    def forward(self, role, prompts, width):
        import torch
        texts = [self.tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        batch = self.tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        if batch["input_ids"].size(1) + 1 > self.model.config.max_position_embeddings:
            raise ValueError("Context overflow")
        with torch.inference_mode():
            logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits
            return logits[:, -1, self.codes[:width]].float().cpu().tolist()

    @lru_cache(maxsize=2048)
    def choose(self, role, system, question, answers):
        n = len(answers)
        orders = BALANCED if n == 5 else [range(n), range(n-1, -1, -1)]
        prompts = []
        for order in orders:
            opts = "\n".join(f"{c}. {answers[i]}" for c, i in zip(LETTERS, order))
            prompts.append([{"role": "system", "content": system},
                            {"role": "user", "content": question + "只答一个选项字母。\n" + opts}])
        logits = self.forward(role, prompts, n)
        return [mean(row[order.index(i)] for row, order in zip(logits, orders)) for i in range(n)]
