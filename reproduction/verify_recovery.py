"""Compare the recovered corpus with the old training cache, without training anything."""
import hashlib
from pathlib import Path

import pyarrow as pa
from transformers import AutoTokenizer

from prepare import dumps, legacy_audit, read, save


def cached(path):
    with pa.memory_map(str(path), "r") as f:
        return pa.ipc.open_stream(f).read_all().to_pylist()


def verify():
    root = Path.home() / "netautollm/export-lora"
    src = root / "experts_training_data.json"
    records = read(src)
    cache_root = Path.home() / ".cache/huggingface/datasets/json"
    matches = [x.parent for x in cache_root.rglob("dataset_info.json")
               if str(src) in read(x).get("download_checksums", {})]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one matching dataset cache, found {len(matches)}")
    cache = matches[0]
    raw = cached(cache / "json-train.arrow")
    token_files = list(cache.glob("cache-*.arrow"))
    if len(token_files) != 1:
        raise RuntimeError("Ambiguous or absent tokenizer cache")
    tokenized = cached(token_files[0])
    adapter = root / "qwen7b_lora"
    state = read(adapter / "checkpoint-815/trainer_state.json")
    tok = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    # Same field order and delimiters as the recovered lora_train.py.
    texts = [
        f"角色：{x['role']}\n角色描述：{x['role_description']}\n"
        f"思考过程：{c['internal_thought']}\n用户：{c['user_input']}\n助手：{c['assistant_response']}"
        for x in records for c in x["conversations"]]
    encoded = tok(texts, truncation=True, max_length=2048, padding=False)
    same = sum(ids == r["input_ids"] == r["labels"] and mask == r["attention_mask"]
               for ids, mask, r in zip(encoded["input_ids"], encoded["attention_mask"], tokenized))
    report = {"source": str(src), "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
              "roles": legacy_audit(src), "records": len(records), "cached_records": len(raw),
              "same_raw_records_in_order": raw == records, "cached_token_rows": len(tokenized),
              "matching_token_rows": same, "all_tokens_match": len(tokenized) == same == len(texts),
              "distinct_questions": len({c["user_input"] for x in records for c in x["conversations"]}),
              "checkpoint": {k: state[k] for k in ("epoch", "global_step", "train_batch_size")}}
    save(Path("recovered/verification.json"), report)
    print(dumps(report))


if __name__ == "__main__":
    verify()
