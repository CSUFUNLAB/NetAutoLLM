"""Deterministic expert replies. The loopback tests execute real generated scripts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from memory import Archive
from mitigation import ExecutionExpert, target_policy
from netautollm import manage


def event(peak):
    return dict(id="test", nodes={"7": {"pps_max": peak, "loss_max": 18}}, edges=[])


class Replies:
    def __init__(self, approve=True, script=None):
        self.approve = approve
        self.script = script
        self.roles = []
        self.reviewed = None

    def ask(self, role, chat, count):
        self.roles.append(role)
        payload = json.loads(chat[-1]["content"])
        if role == "planner":
            return [dict(tools=["flow"])]
        if role == "collector":
            return [dict(summary="pressure", focus=[7])]
        if role == "analyst":
            return [dict(faults=["traffic"], nodes=[7], confidence=.9)] * count
        if role == "executor":
            p = payload["policy"]
            code = self.script or f"limit_udp({p['node']}, {p['cap_pps']})"
            return [dict(script=code, plan="UDP", check="measure", rollback="remove")]
        if role == "tester":
            self.reviewed = payload["proposal"]["script"]
            return [dict(approve=self.approve, feedback="checked")]
        if role == "reviewer":
            assert payload["execution"]["verified"]
            return [dict(case="verified flow", scores=[8]*4)]
        raise AssertionError(role)


class MitigationTests(unittest.TestCase):
    def exercise(self, backend):
        for peak, cap in [(50, 100), (200, 50), (1000, 20), (1001, 10)]:
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as tmp:
                model, archive = Replies(), Archive()
                row = manage(event(peak), model, archive, online=True, scripts=Path(tmp), backend=backend)
                self.assertEqual(row["mitigation"], "executed_verified", row)
                receipt = row["execution"]
                code = model.reviewed.encode()
                self.assertEqual(receipt["sha256"], hashlib.sha256(code).hexdigest())
                self.assertEqual(next(Path(tmp).glob("*.py")).read_bytes(), code)
                self.assertEqual(receipt["pps"], cap)
                self.assertLess(receipt["during"]["delivered"], receipt["before"]["delivered"])
                self.assertEqual(receipt["after"]["delivered"], receipt["before"]["delivered"])
                self.assertEqual(len(archive.entries), 1)

    def test_loopback(self):
        self.exercise("loopback")

    @unittest.skipUnless(os.getenv("TEST_NETNS") == "1", "opt in on Linux")
    def test_namespace(self):
        self.exercise("netns")

    def test_refusal(self):
        for model, peak in [(Replies(False), 500), (Replies(), None),
                            (Replies(script="limit_udp(8, 20)"), 500),
                            (Replies(script="limit_udp(7, 10)"), 500),
                            (Replies(script="limit_udp(7, 20)\nprint(1)"), 500)]:
            with patch.object(ExecutionExpert, "execute") as execute:
                memory = Archive()
                row = manage(event(peak), model, memory, online=True)
                self.assertEqual(row["mitigation"], "manual_review")
                execute.assert_not_called()
                self.assertNotIn("reviewer", model.roles)
                self.assertFalse(memory.entries)

    def test_failure_never_updates(self):
        for error, state in [(subprocess.TimeoutExpired("child", 20), "execution_failed"),
                             (dict(verified=True, restored=False), "verification_failed")]:
            with patch.object(ExecutionExpert, "execute", side_effect=[error]):
                model, memory = Replies(), Archive()
                row = manage(event(500), model, memory, online=True)
                self.assertEqual(row["mitigation"], state)
                self.assertFalse(memory.entries)
                self.assertNotIn("reviewer", model.roles)

    def test_scope(self):
        nodes = event(500)["nodes"]
        diagnosis = dict(faults=["traffic"], nodes=[7])
        for lab in (None, (8, 9000), (7, 22)):
            self.assertIsNone(target_policy(nodes, diagnosis, "lab", lab))
        self.assertEqual(target_policy(nodes, diagnosis, "lab", (7, 9000))["port"], 9000)
        diagnosis["faults"] = ["appdown"]
        self.assertIsNone(target_policy(nodes, diagnosis, "loopback"))


if __name__ == "__main__":
    unittest.main()
