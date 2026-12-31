"""Optional local Qwen2.5 GGUF scorer. Local-only, transient llama.cpp child process."""
import hashlib
import http.client
import json
import math
import os
import secrets
import socket
import subprocess
import time
from prepare import dumps


def qwen_prompt(messages):
    return "".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
                   for m in messages) + "<|im_start|>assistant\n"


class LocalModel:
    def __init__(self, binary, path, output):
        self.binary, self.path = binary.resolve(), path.resolve()
        self.cache = {}
        self.output = output / "calls.jsonl"
        self.token = secrets.token_hex(24)

    def post(self, path, data=None):
        conn = self.connection
        try:
            headers = {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"}
            conn.request("GET" if data is None else "POST", path,
                         None if data is None else dumps(data).encode("utf-8"), headers)
            response = conn.getresponse()
            raw = response.read()
            if response.status == 503:
                raise ConnectionError("Starting")
            if response.status != 200:
                raise RuntimeError(f"Local backend returned {response.status}: {raw[:350]!r}")
            return json.loads(raw)
        except BaseException:
            conn.close()
            raise

    def __enter__(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
        env["LLAMA_API_KEY"] = self.token
        cmd = [str(self.binary), "--model", str(self.path), "--host", "127.0.0.1",
               "--port", str(self.port), "--offline", "--no-webui", "--no-slots",
               "-np", "5", "-c", "10240", "-b", "2048", "-ub", "512", "-ngl", "99", "-cram", "128",
               "--kv-unified"]
        self.log = self.output.with_name("runtime.log").open("wb")
        self.proc = subprocess.Popen(cmd, env=env, cwd=self.binary.parent, stdin=subprocess.DEVNULL,
                stdout=self.log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(300):
                if self.proc.poll() is not None:
                    raise RuntimeError("Local server stopped; see runtime.log")
                try:
                    if self.post("/health")["status"] == "ok":
                        break
                except (ConnectionError, OSError):
                    pass
                time.sleep(.4)
            else:
                raise RuntimeError("Local model timed out")
            self.codes = []
            for letter in "ABCDE":
                ids = self.post("/tokenize", {"content": letter, "add_special": False})["tokens"]
                if len(ids) != 1 or ids[0] in self.codes:
                    raise ValueError("Expected single-letter tokens")
                self.codes.append(ids[0])
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        self.connection.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()

    def forward(self, role, prompts, width):
        key = hashlib.sha256(dumps([role, prompts, width]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key], key
        if not 2 <= width <= 5:
            raise ValueError("Decisions only")
        # Equal additive bias leaves pairwise log-odds unchanged; recover every option, including tails.
        payload = {"prompt": [qwen_prompt(p) for p in prompts], "n_predict": 1, "n_probs": width,
                   "logit_bias": [[c, 64.0] for c in self.codes[:width]], "temperature": 1.,
                   "top_p": 1., "top_k": width, "min_p": 0., "repeat_penalty": 1.,
                   "seed": 17, "cache_prompt": True, "post_sampling_probs": True, "stream": False}
        results = self.post("/completion", payload)
        if not isinstance(results, list) or len(results) != len(prompts):
            raise RuntimeError("Incomplete local batch")
        if all("index" in result for result in results):
            results = sorted(results, key=lambda r: r["index"])
            if [r["index"] for r in results] != list(range(len(prompts))):
                raise ValueError("Local prompt order mismatch")
        values = []
        for result in results:
            if result.get("truncated"):
                raise ValueError("Context overflow")
            probs = result["completion_probabilities"][0]
            if "top_logprobs" in probs:
                scores = {s["id"]: s["logprob"] for s in probs["top_logprobs"]}
            elif "top_probs" in probs or "probs" in probs:
                scores = {s["id"]: math.log(s["prob"]) for s in probs.get("top_probs", probs.get("probs"))}
            else:
                raise ValueError("Unexpected local probability schema: " + str(probs)[:300])
            if set(scores) != set(self.codes[:width]):
                raise ValueError(f"Missing letter score: {str(probs)[:380]}")
            values.append([scores[c] for c in self.codes[:width]])
        self.cache[key] = values
        with self.output.open("a", encoding="utf-8") as f:
            f.write(dumps(dict(key=key, role=role, prompts=prompts, width=width, value=values)) + "\n")
        return values, key
