import tempfile
import unittest
from pathlib import Path

from collaboration import Mode, Team, majority
from dual_pool import Board, Library
from experts import ROLES
from focused_team import FocusedTeam
from frozen_roles import permute_scores
from prepare import read, save
from team_review import guard, process
from team_score import summary


class Fake:
    def __init__(self):
        self.calls = []
        self.drafts = 0

    def forward(self, role, prompts, width):
        self.calls.append((role, prompts))
        if width == 0:
            self.drafts += 1
            text = "不完整" if self.drafts == 1 else "离线回放副本。验收吞吐量。回退时丢弃副本。"
            return text, str(len(self.calls))
        rows = []
        for p in prompts:
            options = p[1]["content"].splitlines()[-width:]
            target = options[0][3:]
            if role == "planner":
                target = "先用已有"
            if role == "tester":
                target = "符合"
            if role == "analyst":
                target = "异常流量"
            if role == "reviewer":
                target = "7分"
            rows.append([8. if item[3:].startswith(target) else 0. for item in options])
        return rows, str(len(self.calls))


def sample():
    return {"id": "HIDDEN_EVENT", "faults": ["HIDDEN_FAULT"], "source": {
        "task": "诊断", "nodes": {"1": {}}, "edges": [], "windows": b"[]",
        "profile": dict(early=False, rtt_gain=0, loss=0, typical=10, max_p95=2000)}}


class TestCollaborativeReplay(unittest.TestCase):
    def test_shared_immutable_and_dependencies(self):
        src = {"a": [{"metric": 8}]}
        b = Board(src)
        src["a"].clear()
        b.read("source")["a"].clear()
        self.assertEqual(b.read("source")["a"][0]["metric"], 8)
        history = []
        graph = {"plan": ((), lambda: history.append(1) or [1]),
                 "collect": (("plan",), lambda x: x + [2])}
        b.request("collect", graph).clear()
        self.assertEqual(b.read("collect"), [1, 2])
        self.assertEqual(b.status(), {"plan": "done", "collect": "done"})
        b.reset("disagreement")
        self.assertEqual(b.status(), {"plan": "done"})
        self.assertEqual(b.request("collect", graph), [1, 2])
        self.assertEqual(history, [1])
        with self.assertRaises(ValueError):
            b.request("a", {"a": (("a",), lambda _: 0)})
        with self.assertRaises(PermissionError):
            Board(src, False).read("source")

    def test_isolated_capabilities(self):
        lib = Library()
        collector = lib.session("collector")
        with self.assertRaises(PermissionError):
            collector.use("check_interruption", True)
        with self.assertRaises(PermissionError):
            lib.session("analyst", False).use("check_interruption", True)
        self.assertEqual(lib.session("analyst", False).context("raised throughput"), ("", 0))
        self.assertIn("参考经验", lib.session("analyst").context("raised throughput")[0])
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for role in ROLES:
                save(folder / (role+".json"), [])
            save(folder / "planner.json", [{"role": "analyst"}])
            with self.assertRaises(ValueError):
                Library(history=folder)

    def test_deferred_archive(self):
        library = Library(notes=False)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "cases"
            pending = [dict(sequence=i, role="analyst", signature=key, case="note"+str(i), scores=[value]*4)
                       for i, (key, value) in enumerate([("load", 4), ("load", 9), ("load", 7),
                                                         ("load latency", 10), ("missing", 9)])]
            actions = library.commit(pending, folder)
            self.assertEqual(actions, {"append": 2, "replace": 1, "keep": 2})
            self.assertEqual(read(folder / "analyst.json")[0]["case"], "note1")
            self.assertEqual(library.session("analyst").context("load")[1], 0)
            self.assertEqual(read(folder / "tester.json"), [])
            self.assertIn("note1", Library(history=folder, notes=False).session("analyst").context("load")[0])

    def test_vote_and_alignment(self):
        self.assertEqual(permute_scores([[1, 3], [5, 1]], [[0, 1], [1, 0]]), [1, 4])
        with self.assertRaises(ValueError):
            majority([0]*5, 2, "seed")
        results = [majority([0]*5, 3, s) for s in range(20)]
        self.assertEqual({r["failure"] for r in results}, {"low_probability", "no_majority"})
        self.assertTrue(all(r["choice"] is None for r in results))
        self.assertEqual(majority([8, 0], 3, "paired")["votes"][0], majority([8, 0], 1, "paired")["votes"][0])

    def test_handoff_and_no_labels(self):
        for public in (False, True):
            model = Fake()
            team = FocusedTeam(model, Library(), Mode(public=public), sample(), 0, "full")
            p = team.run(0)
            self.assertEqual(p["class"], 2)
            self.assertNotIn("HIDDEN", str(model.calls))
            self.assertNotIn("结合拓扑交叉核验", str(model.calls))
            self.assertEqual("flags" in p["attempts"][0]["report"], public)
            self.assertEqual("持续时延上升：" in str(model.calls[-1]), public)
            self.assertEqual([a["role"] for a in p["calls"]], ["planner", "collector", "analyst"])

    def test_abstain_and_retry(self):
        class Uncertain(Team):
            def analyze(self, report, turn):
                return {"logits": [1]*5}

            def collect(self, plan, turn):
                return {"round": turn}
        p = Uncertain(Fake(), Library(), Mode(), sample(), 0).run(0)
        self.assertEqual(p["status"], "abstain")
        self.assertEqual(len(p["attempts"]), 2)
        self.assertEqual(sum(a["state"] == "reset" for a in p["trace"]), 1)
        self.assertEqual(p["attempts"][-1]["report"]["round"], 1)
        m = summary([dict(id=p["id"], faults=[], roots=[])], [p], {p["id"]: 0})
        self.assertEqual(m["correct"], 0)
        self.assertEqual(m["confusion_with_abstain"][0][-1], 1)

    def test_post_diagnosis_feedback(self):
        model, lib = Fake(), Library()
        p = Team(model, lib, Mode(), sample(), 0).run(0)
        item, pending = process(model, lib, p, 0)
        self.assertEqual(item["actions_executed"], 0)
        self.assertEqual(item["outcome"], "offline_checked")
        self.assertEqual(item["scores"], [7]*4)
        self.assertEqual(len(item["proposals"]), 2)
        self.assertEqual(set(r["role"] for r in pending), set(ROLES))
        self.assertTrue(guard("离线副本。验收。回退。sudo test。"))
        for k, outcome in [(None, "abstain"), (0, "monitor")]:
            item, pending = process(model, lib, dict(p, **{"class": k}), 0)
            self.assertEqual(item["outcome"], outcome)
            self.assertEqual(item["proposals"], [])
            if k is None:
                self.assertEqual(pending, [])

    def test_budget_does_not_override_risk_or_fill_in_missing_body(self):
        class Unsafe(Fake):
            def forward(self, role, prompts, width):
                if not width:
                    return "立即重启生产环境。", "unsafe"
                return super().forward(role, prompts, width)

        lib = Library()
        result = Team(Fake(), lib, Mode(), sample(), 0).run(0)
        item, pending = process(Unsafe(), lib, result, 0, bounded=True)
        self.assertEqual(item["outcome"], "manual_review")
        self.assertEqual(len(item["proposals"]), 2)
        self.assertEqual(pending, [])
        self.assertEqual(item["actions_executed"], 0)


if __name__ == "__main__":
    unittest.main()
