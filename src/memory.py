import math
from collections import Counter

from data import read, save


def signature(evidence):
    """Describe measured symptoms, omitting capture identity, node IDs and predictions."""
    groups = []
    for row in evidence["nodes"].values():
        for k, value in row.items():
            if not isinstance(value, (float, int)) or not math.isfinite(value):
                continue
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


# Authored measurement notes, never extracted from event labels or model answers.
NOTES = {
    "planner": [
        ("network with many nodes and multiple flows", "全网先核对数据覆盖和链路关系，再按异常信号逐项验证。"),
        ("network with incomplete measurements", "关键字段缺失时安排补采，不对缺失项赋零。")],
    "collector": [
        ("connection stopped early", "检查同一接收端的其他连接，避免跨设备比较时钟。"),
        ("unusually high throughput", "看高分位吞吐与常态的倍数，区分负载强度。"),
        ("persistent delay or packet loss", "持续时延上升和持续丢包分别核对，保留缺测标记。")],
    "analyst": [
        ("connection stopped early", "提前中断应有时间差证据，单凭丢包或高负载不能推断连接中断。"),
        ("raised throughput", "负载偏高与数量级上升强度不同，注意是否另有独立的质量问题。"),
        ("extremely high throughput", "检查时延和丢包中是否有任一项持续异常，高吞吐本身不证明质量恶化。"),
        ("sustained latency increase", "时延依据首尾时段的差值，不能用单点峰值代替。"),
        ("persistent packet loss", "持续丢包本身就是质量问题，即使时延没有上升也不能忽略。"),
        ("stable network measurements", "以观测为准，不从缺失记录推断故障。")],
    "continuity": [
        ("single stream ends long before other active peers", "一条连接结束后，同接收端多条对照连接继续上报较长时间，才支持局部提前中断。"),
        ("connections end together with small timing offsets", "多条连接几乎同时结束，几个采样窗口的先后差异可能是自然收尾。"),
        ("temporary gaps followed by resumed transmission", "有空窗却在随后恢复传输，需要区分短暂空窗和持续停传。"),
        ("insufficient comparable peer streams", "对照连接不足时，连续性无法核实，应保留其他维度的判断。"),
    ],
    "load": [
        ("very large sustained throughput relative to peers", "同侧多条链路作对照。若高分位和中位数都很突出，应保留强负载证据，另核实质量。"),
        ("throughput rises late compared with own baseline", "全程中位数可能掩盖末段突增，应比较同条链路前后两段及同时段其他链路。"),
        ("brief peak but typical median throughput", "短时峰值占比很小，要结合多窗口占比，单个尖峰不足以证明持续高负载。"),
        ("steady throughput near peer levels", "相对同侧其他链路和自身基线均稳定时，时延恶化不能单独证明负载异常。"),
    ],
    "quality": [
        ("persistent increase in round trip latency", "从首段到末段持续上升的往返时延是质量恶化证据，同时检查是否有负载突增。"),
        ("persistent receiver packet loss with stable or missing latency", "接收侧持续丢包能独立反映损伤，即使发送侧时延正常或不可测。"),
        ("brief latency peaks or sporadic loss", "零星慢窗口可能来自排队，检查末段超限占比与持续丢包，勿把峰值当成持续退化。"),
        ("stable delay and little loss", "负载升高可能没有伴随质量退化。稳定的时延和低丢包应独立保留。"),
    ],
}

def role_indexes(encoder):
    """Share the encoder only. Each reviewer retrieves from a distinct index."""
    indexes = {}
    for role, notes in NOTES.items():
        index = Archive()
        index.vector = encoder.vector
        index.entries = [dict(role=role, signature=k, case=v) for k, v in notes]
        indexes[role] = index
    return indexes
