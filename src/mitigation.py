"""Constrain the executor to a single, reviewed, bounded operation (paper §4.5)."""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Fig. 12 intervals, Fig. 13 caps. At exactly 50 and 200 use the lower band.
BANDS = ((50, 100), (200, 50), (1000, 20), (math.inf, 10))
HEADER = """import sys
sys.path.insert(0, sys.argv[1])
from traffic import limit_udp
"""


def target_policy(nodes, diagnosis, backend, lab=None):
    """Bind to the top-ranked observed node, never a label or an arbitrary host."""
    if "traffic" not in diagnosis["faults"]:
        return None
    node = diagnosis["nodes"][0]
    peak = nodes[str(node)].get("pps_max")
    if (type(peak) not in (float, int) or not 0 < peak < math.inf or
            type(node) is not int or not 0 < node <= 2**31-1):
        return None
    rate = next(rate for bound, rate in BANDS if peak <= bound)
    if backend == "lab":
        if (not lab or lab[0] != node or type(lab[1]) is not int or not 1024 <= lab[1] <= 65535):
            return None
        return dict(node=node, observed_pps=peak, cap_pps=rate, backend=backend, port=lab[1],
                    scope=f"仅限实验命名空间 nalab-{node} 的 nal0 接口 UDP {lab[1]}，3 秒后撤销")
    return dict(node=node, observed_pps=peak, cap_pps=rate, backend=backend,
                scope="一次性 UDP 实验流，验证后自动撤销")


class ExecutionExpert:
    """The model writes a one-call Python program. Only its exact safe subset runs."""
    def __init__(self, ask, policy):
        self.ask = ask
        self.policy = policy

    def generate(self, context, feedback):
        answer = self.ask("executor", {**context, **feedback})
        fields = ("plan", "check", "rollback", "script")
        if not all(isinstance(answer.get(k), str) and 0 < len(answer[k].strip()) <= 700
                   for k in fields):
            raise ValueError("请给出完整脚本、方案、验收和回滚条件")
        call = answer["script"].strip()
        match = re.fullmatch(r"limit_udp\(([1-9][0-9]{0,9}), *([1-9][0-9]{0,2})\)", call)
        if not match or tuple(map(int, match.groups())) != (self.policy["node"], self.policy["cap_pps"]):
            raise ValueError("脚本只能调用一次 limit_udp，节点和速率必须符合 policy")
        return dict(plan=answer["plan"], check=answer["check"], rollback=answer["rollback"],
                    script=HEADER + call + "\n")

    def execute(self, script, folder):
        node, rate, backend = (self.policy[k] for k in ("node", "cap_pps", "backend"))
        # Validate the entire reviewed source again at the execution boundary.
        if (backend not in ("loopback", "netns", "lab") or type(node) is not int or
                type(rate) is not int or rate not in (100, 50, 20, 10) or
                not script.startswith(HEADER) or
                not re.fullmatch(rf"limit_udp\({node}, *{rate}\)\n", script[len(HEADER):])):
            raise ValueError("Unapproved program")
        digest = hashlib.sha256(script.encode("ascii")).hexdigest()
        if folder is not None:
            folder.mkdir(mode=0o700, exist_ok=True, parents=True)
            (folder / (digest + ".py")).write_bytes(script.encode("ascii"))
        # Execute the immutable reviewed bytes, not a file that can change after review.
        prefix, inode = [], 0
        port = self.policy.get("port", 0)
        if backend == "lab":
            enter = shutil.which("nsenter", path="/usr/bin:/bin")
            if sys.platform != "linux" or not enter or type(port) is not int or not 1024 <= port <= 65535:
                raise RuntimeError("Invalid Linux lab configuration")
            inode = os.stat("/proc/self/ns/net").st_ino
            prefix = [enter, f"--net=/run/netns/nalab-{node}", "--"]
        elif backend == "netns":
            unshare = shutil.which("unshare", path="/usr/bin:/bin")
            if sys.platform != "linux" or not unshare:
                raise RuntimeError("Linux unshare is required for netns")
            inode = os.stat("/proc/self/ns/net").st_ino
            prefix = [unshare, "--user", "--map-root-user", "--net", "--"]
        command = [*prefix, sys.executable, "-I", "-B", "-S", "-c", script,
                   str(Path(__file__).resolve().parent), backend, str(inode), str(port)]
        process = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                 timeout=20, text=True, errors="replace", shell=False)
        if process.returncode:
            raise RuntimeError(f"script exited {process.returncode}: {process.stderr[-360:]}")
        receipt = json.loads(process.stdout)
        if not isinstance(receipt, dict) or any(receipt.get(k) != v for k, v in
                                                (("node", node), ("pps", rate), ("backend", backend))):
            raise ValueError("Receipt does not match the reviewed action")
        if backend == "lab" and receipt.get("port") != port:
            raise ValueError("Unexpected service port")
        return dict(receipt, sha256=digest)
