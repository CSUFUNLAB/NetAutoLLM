"""Controlled traffic endpoints for the executor's generated Python program."""
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager, ExitStack


def command(program, *args):
    path = shutil.which(program, path="/usr/sbin:/usr/bin:/sbin:/bin")
    if not path:
        raise RuntimeError(f"{program} unavailable")
    return subprocess.run([path, *args], check=True, timeout=3, capture_output=True, text=True)


def isolated_network(parent_inode):
    # Refuse to install any rule in the parent's network namespace.
    if (sys.platform != "linux" or not parent_inode or
            os.stat("/proc/self/ns/net").st_ino == parent_inode or
            {name for _, name in socket.if_nameindex()} != {"lo"}):
        raise RuntimeError("Expected a fresh network namespace with only loopback")
    command("ip", "link", "set", "lo", "up")


@contextmanager
def kernel_filter(port, pps, parent_inode):
    isolated_network(parent_inode)
    match = ["-i", "lo", "-p", "udp", "-s", "127.0.0.1", "-d", "127.0.0.1",
             "--dport", str(port)]
    # Insert DROP first, then put a limited ACCEPT in front. Never change a policy.
    rules = [["-j", "DROP"],
             ["-m", "limit", "--limit", f"{pps}/second", "--limit-burst", "1", "-j", "ACCEPT"]]
    with ExitStack() as cleanup:
        for rule in rules:
            command("iptables", "-I", "INPUT", "1", *match, *rule)
            cleanup.callback(command, "iptables", "-D", "INPUT", *match, *rule)
        for rule in rules:
            command("iptables", "-C", "INPUT", *match, *rule)
        yield None


class Gate:
    """One-token bucket in the forwarding path of a dedicated UDP relay."""
    def __init__(self):
        self.interval = 0
        self.next_packet = 0

    @contextmanager
    def limit(self, pps):
        self.interval = 1 / pps
        try:
            yield
        finally:
            self.interval = self.next_packet = 0

    def forward(self, payload, relay, destination):
        now = time.monotonic()
        if now >= self.next_packet:
            relay.sendto(payload, destination)
            self.next_packet = now + self.interval


def live_limit(node, pps, port, parent_inode):
    """A short trial on one operator-selected UDP service in a named lab namespace."""
    from datetime import datetime, timedelta, timezone
    from secrets import token_hex

    current = os.stat("/proc/self/ns/net").st_ino
    target = os.stat(f"/run/netns/nalab-{node}").st_ino
    if (not parent_inode or current == parent_inode or current != target
            or not 1024 <= port <= 65535 or not socket.if_nametoindex("nal0")):
        raise RuntimeError("Invalid lab namespace, interface or service port")

    def ipt(*args):
        return command("iptables", "-w", "1", *args).stdout

    chain = "NAL_" + token_hex(6)
    # Match only the selected ingress service. Expire even if the worker is killed.
    stop = datetime.now(timezone.utc) + timedelta(seconds=15)
    match = ["-i", "nal0", "-p", "udp", "--dport", str(port),
             "-m", "time", "--datestop", stop.strftime("%Y-%m-%dT%H:%M:%S"), "-j", chain]
    with ExitStack() as cleanup:
        ipt("-N", chain)
        cleanup.callback(ipt, "-X", chain)
        cleanup.callback(ipt, "-F", chain)
        # Permitted packets still go through the node's existing policy.
        ipt("-A", chain, "-m", "limit", "--limit", f"{pps}/second",
            "--limit-burst", "1", "-j", "RETURN")
        ipt("-A", chain, "-j", "DROP")
        ipt("-I", "INPUT", "1", *match)
        cleanup.callback(ipt, "-D", "INPUT", *match)
        ipt("-C", "INPUT", *match)
        time.sleep(3)
        listing = ipt("-L", chain, "-n", "-v", "-x")
        counts = {}
        for line in listing.splitlines():
            fields = line.split()
            if len(fields) >= 3 and fields[0].isdigit():
                counts[fields[2]] = int(fields[0])
    # Deleting a referenced chain fails. A failed cleanup cannot yield success.
    passed, dropped = counts["RETURN"], counts["DROP"]
    print(json.dumps(dict(backend="lab", node=node, pps=pps, port=port, chain=chain,
                          passed=passed, dropped=dropped, restored=True,
                          verified=passed > 0 and dropped > 0)))


def limit_udp(node, pps):
    """Run on a private UDP path, count at the sink, remove the rule and re-probe."""
    backend, inode = sys.argv[2], int(sys.argv[3])
    if backend not in ("loopback", "netns", "lab") or pps not in (100, 50, 20, 10):
        raise ValueError("Unsupported rate or backend")
    if backend == "lab":
        return live_limit(node, pps, int(sys.argv[4]), inode)
    if backend == "netns":
        isolated_network(inode)
    gate = Gate()
    with ExitStack() as stack:
        def endpoint():
            sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            sock.bind(("127.0.0.1", 0))
            sock.setblocking(False)
            return sock

        sender, relay, sink = endpoint(), endpoint(), endpoint()
        port = relay.getsockname()[1]

        def drain(sock, peer):
            while True:
                try:
                    data, addr = sock.recvfrom(64)
                except BlockingIOError:
                    return
                if peer == addr:
                    yield data

        def probe(phase):
            start = time.monotonic()
            packets = [f"{node}:{phase}:{i}".encode() for i in range(48)]
            for i, payload in enumerate(packets):
                sender.sendto(payload, relay.getsockname())
                for item in drain(relay, sender.getsockname()):
                    gate.forward(item, relay, sink.getsockname())
                if i % 4 == 3:
                    time.sleep(.01)
            for item in drain(relay, sender.getsockname()):
                gate.forward(item, relay, sink.getsockname())
            elapsed = time.monotonic() - start
            time.sleep(.01)
            received = set(drain(sink, relay.getsockname())).intersection(packets)
            return dict(sent=len(packets), delivered=len(received), seconds=round(elapsed, 5))

        before = probe("before")
        policy = kernel_filter(port, pps, inode) if backend == "netns" else gate.limit(pps)
        with policy:
            during = probe("during")
        after = probe("after")

    # A blocked path, an unchanged path and failed restoration are all failures.
    restored = after["delivered"] == after["sent"]
    verified = (before["delivered"] == before["sent"] and restored
                and 1 < during["delivered"] < during["sent"]
                and during["delivered"] <= 1 + math.ceil(pps * during["seconds"]))
    print(json.dumps(dict(backend=backend, node=node, pps=pps, port=port, before=before,
                          during=during, after=after, verified=verified, restored=restored)))
