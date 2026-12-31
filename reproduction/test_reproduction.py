import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from backends import Rules, decode
from curriculum import build, exercise
from experts import ROLES
from memory import Archive
from metrics import rouge, score
from pipeline import Tree, vote
from prepare import intervals, parse_name, prepare, read, rows, timing
from train import encode, split


class ReplayTests(unittest.TestCase):
    def test_no_traffic_and_gaps(self):
        info = timing([(1, 0), (1, 20), (2, 0), (2, 90), (3, 90)], 10)
        self.assertEqual(info["1"], {"early_end_s": 70, "gap_pct": 33.33})
        self.assertEqual(info["3"]["early_end_s"], 0)

    def test_timestamps_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "a.csv"
            f.write_text("timesecs,start,end,bits_per_second,rtt,lost_percent\n"
                         "120,0,1,1000,1200,\n120,1,2,0,,1\n120,1,2,0,,1\n")
            stats = Counter()
            self.assertEqual(list(intervals(f, stats)), [(120, {"kbps": 1., "rtt": 1.2}),
                                                        (121, {"kbps": 0., "loss": 1.})])
            self.assertEqual(stats["duplicate_intervals"], 1)

    def test_multiple_sessions_labels_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            node = base / "data_delayloss_node_8_traffic_node_9_2" / "node_8"
            node.mkdir(parents=True)
            def session(t):
                return json.dumps({"start": {"timestamp": {"timesecs": t}},
                                   "intervals": [{"streams": [{"start": 0, "end": 1, "bits_per_second": 1000}]}]})
            (node / "8_7_0.json").write_text(session(100) + "\n" + session(140))
            (node / "warning.json").write_text("Not usable telemetry")
            out = base / "out"
            audit = prepare(base, out)
            self.assertEqual(audit["scanned"]["iperf_sessions"], 2)
            self.assertEqual(audit["missing_root_cases"], 1)
            self.assertEqual(read(out / "labels.json")[0]["roots"], [8, 9])
            self.assertEqual(len(list(rows(out / "windows.jsonl"))), 2)
            item = next(rows(out / "evidence.jsonl"))
            self.assertEqual(set(item), {"id", "nodes", "edges"})
            self.assertEqual(parse_name("data_normal_node_0_0"), ([], []))

    def test_vote_invalid_and_abstain(self):
        yes = {"faults": ["traffic"], "nodes": [3], "confidence": .8}
        self.assertIsNone(vote([{}, yes, dict(yes, nodes=[8])], {3}))
        self.assertIsNone(vote([dict(yes, confidence=.25)], {3}))
        self.assertIsNone(vote([dict(yes, nodes=[True])], {1}))
        self.assertEqual(vote([yes, {}, yes], {3})["nodes"], [3])
        self.assertEqual(decode('output\n' + json.dumps(yes) + " end"), yes)
        with self.assertRaises(ValueError):
            vote([yes, yes], {3})

    def test_metrics(self):
        labels = [{"id": 1, "faults": ["traffic"], "roots": [3, 4]},
                  {"id": 2, "faults": [], "roots": []}]
        pred = [{"id": 1, "status": "ok", "faults": ["traffic"], "nodes": [5, 3, 4]},
                {"id": 2, "status": "abstain", "faults": [], "nodes": []}]
        result = score(labels, pred)
        self.assertEqual(result["location"]["top2"]["recall"], .5)
        self.assertEqual(result["location"]["top3"]["all_hit"], 1.)
        self.assertEqual(result["coverage"], .5)
        self.assertEqual(result["detection"]["accuracy"], .5)
        with self.assertRaises(ValueError):
            score(labels, pred[:1])
        self.assertEqual(rouge("网络正常", "网络正常")["L"]["f1"], 1)
        self.assertEqual(rouge("节点", "节点正常")["1"]["precision"], .5)

    def test_pipeline_and_privacy(self):
        obs = list(exercise(random.Random(3), ("traffic",)))[1][1]
        engine = Rules()
        result = Tree(engine, votes=1).run({"id": 1, **obs})
        self.assertEqual([e["role"] for e in result["trace"]], list(ROLES))
        self.assertEqual(result["mitigation"], "reviewed_offline")
        self.assertNotIn("memory", result)
        result = Tree(engine, votes=1, public=False).run({"id": 2, **obs})
        self.assertEqual(result["status"], "abstain")
        self.assertEqual(len(result["trace"]), 5)
        a = Archive()
        self.assertEqual(a.update("analyst", "packet loss", "one", [5]*4)["action"], "append")
        self.assertEqual(a.update("analyst", "packet loss", "two", [6]*4)["action"], "replace")
        self.assertEqual(a.lookup("analyst", "packet loss"), ["two"])
        self.assertFalse(a.lookup("tester", "packet loss"))

    def test_split_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp), 30, 42)
            records = list(rows(Path(tmp) / "examples.jsonl"))
            for role in ROLES:
                tr, val = split([r for r in records if r["role"] == role], 42)
                self.assertTrue(tr and val)
                self.assertFalse({r["group"] for r in tr} & {r["group"] for r in val})

        class FakeTokenizer:
            @staticmethod
            def apply_chat_template(chat, tokenize, add_generation_prompt):
                return [1, 2] if add_generation_prompt else [1, 2, 3, 4]
        self.assertEqual(encode(FakeTokenizer(), records[0], 4)[1], [-100, -100, 3, 4])
        self.assertIsNone(encode(FakeTokenizer(), records[0], 3))


if __name__ == "__main__":
    unittest.main()
