import argparse
import json
from pathlib import Path

from netautollm import Archive, ROLES, dumps, manage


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
    def __init__(self, base, adapters=None, seed=42):
        import torch
        from peft import PeftModel
        paths = {role: adapters / role for role in ROLES} if adapters else {}
        for path in paths.values():
            cfg = json.loads((path / "adapter_config.json").read_text(encoding="utf8"))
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
        return [decode(t) for t in texts]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--adapters", type=Path)
    parser.add_argument("--data", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--votes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    if args.votes <= 0 or args.votes % 2 == 0:
        parser.error("--votes must be a positive odd number")
    with (args.data / "evidence.jsonl").open(encoding="utf8") as f:
        events = sorted(map(json.loads, f), key=lambda e: e["id"])
    if not events or len({e["id"] for e in events}) != len(events):
        raise ValueError("Expected unique capture IDs")
    if args.out.exists():
        raise FileExistsError(args.out)
    memory = Archive(args.encoder)
    model = LocalLLM(args.base, args.adapters, args.seed)
    args.out.mkdir(parents=True, mode=0o700)
    with (args.out / "predictions.jsonl").open("x", encoding="utf8") as out:
        for event in events:
            row = manage(event, model, memory, votes=args.votes, online=args.online)
            print(dumps(row), file=out, flush=True)
    if args.online:
        (args.out / "cases.json").write_text(dumps(memory.entries), encoding="utf8")


if __name__ == "__main__":
    main()
