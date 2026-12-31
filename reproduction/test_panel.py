import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dual_pool import Library
from panel import Panel, Variant, Desk, offices, vote, ROLES, instructions
from panel_tools import streams, continuity, load, quality
from panel_evidence import combine, local_prompt
from prepare import read, save


def telemetry():
    values = []
    for sender in (1, 2, 3):
        for i in range(12):
            v = 100 if sender != 1 or i < 6 else 500
            values.append([sender, sender, 10, i*10, {"kbps": v, "rtt": 20 if i < 6 else 320}])
            if sender != 1 or i < 6:
                values.append([10, sender, 10, (i+100)*10, {"kbps": v, "loss": 0}])
    return values


class Fixed:
    def __init__(self):
        self.calls = []

    def forward(self, role, prompts, width):
        self.calls.append((role, prompts))
        return [[1.]*width for p in prompts], role


class PanelChecks(unittest.TestCase):
    def test_joint_probabilities(self):
        from itertools import product
        from symptoms import rule
        from panel_evidence import LEVELS
        for states in product(range(2), range(3), range(2)):
            p = {r: [float(x == choice) for x in range(len(LEVELS[r]))]
                 for r, choice in zip(ROLES, states)}
            joint = combine(p)
            self.assertAlmostEqual(sum(joint), 1)
            ref = rule(dict(early=bool(states[0]), load=("usual", "raised", "extreme")[states[1]],
                            lag=bool(states[2]), loss=False))
            self.assertEqual(joint[ref], 1)
        probs = {"continuity":[.9,.1],"load":[.2,.1,.7],"quality":[.1,.9]}
        self.assertAlmostEqual(combine(probs)[4], .9*.7*.9)
        with self.assertRaises(ValueError):
            combine(dict(probs, load=[1,1,1]))

    def test_scoped_questions(self):
        flags = dict(load="extreme", early=False, lag=True, loss=True)
        facts = offices(Library())
        headings = ["单条连接明显提前停止", "负载水平", "持续时延上升"]
        for r in ROLES:
            fact = facts[r].measure(streams(telemetry()))
            note = facts[r].retrieve(fact)
            sys, q = local_prompt(r, flags, {"max_p95": 9876, "typical": 99}, fact, note, "full")
            self.assertIn(note["note"], sys)
            self.assertIn(fact.text, q)
            for role, keyword in zip(ROLES,headings):
                self.assertEqual(keyword in q, r == role)
            self.assertEqual("9876" in q, r == "load")
            sys, q = local_prompt(r,flags,{},fact,note,"flags_only")
            self.assertNotIn(note["note"],sys)
            self.assertNotIn(fact.text,q)

    def test_evidence_clocks(self):
        sample = telemetry()
        flow = streams(sample[::-1])
        self.assertEqual(continuity(flow).measures["early"], 60)
        self.assertEqual(continuity(flow).measures["later"], 2)
        self.assertEqual(quality(flow).measures["gain"], 300)
        self.assertEqual(load(flow).measures["gain"], 5)
        self.assertEqual(load(flow).measures["share"], 50)
        with self.assertRaises(ValueError):
            streams(sample + sample[:1])
        for check in (continuity, load, quality):
            self.assertEqual(check({}).measures, {})

    def test_missing_and_peer_overlap(self):
        self.assertFalse(continuity(streams([[8,i,8,i*100+t,{}]
                         for i in (1,2,3) for t in (0,10,20)])).measures)
        x = quality(streams([[10,1,10,t,{"loss": 8}] for t in (0,10,20)]))
        self.assertIsNone(x.measures["gain"])
        self.assertEqual(x.measures["lost"], 100)

    def test_boundary(self):
        desks = offices(Library())
        facts = {r: desk.measure(streams(telemetry())) for r, desk in desks.items()}
        with self.assertRaises(PermissionError):
            desks["load"].retrieve(facts["quality"])
        with TemporaryDirectory() as where:
            save(Path(where)/"load.json", read(Path(__file__).with_name("panel_notes")/"quality.json"))
            with self.assertRaises(ValueError):
                Desk("load", Library().encoder.vector, Path(where))
        for role, d in desks.items():
            note = d.retrieve(facts[role])
            self.assertTrue(note["id"].startswith(role + "-"))
            self.assertIsNone(d.retrieve(d.measure({})))

    def test_split_and_recheck(self):
        logits = {r: [30. if i == j else 0. for i in range(5)] for j,r in enumerate(ROLES)}
        self.assertEqual(vote(logits,"seed")["failure"], "no_majority")
        logits["load"] = logits["continuity"]
        self.assertEqual(vote(logits, "seed")["choice"], 0)
        self.assertEqual(vote({r:[0]*5 for r in ROLES}, "seed", True)["failure"], "low_probability")
        with self.assertRaises(ValueError):
            vote({"load": logits["load"]}, "seed")

    def test_sealed_views(self):
        raw = telemetry()
        from link_profile import aggregate, describe
        record = dict(id="DO_NOT_SHARE", faults=["GOLD"],
                      source=dict(task="test", nodes={}, edges=[], windows=json.dumps(raw).encode(),
                                  profile=describe(aggregate(raw))))
        model = Fixed()
        lib = Library()
        desks = offices(lib)
        team = Panel(model, lib, record, 0, desks, Variant())
        p = team.run(0)
        self.assertEqual(p["status"], "abstain")
        self.assertEqual(len(p["attempts"]), 2)
        self.assertNotIn("DO_NOT_SHARE", str(model.calls))
        self.assertNotIn("GOLD", str(model.calls))
        findings = {r: desks[r].measure(streams(raw)) for r in ROLES}
        for role in ROLES:
            calls = [str(prompts) for name,prompts in model.calls if name == "analyst_" + role]
            self.assertEqual(len(calls), 2)
            for peer in ROLES:
                self.assertEqual(findings[peer].text in calls[0], peer==role)
                self.assertIn(findings[peer].text, calls[1])
                if role != peer:
                    self.assertNotIn(desks[peer].retrieve(findings[peer])["note"], str(calls))
        self.assertEqual(len(team.run(0, Variant(recheck=False))["attempts"]), 1)
        with self.assertRaises(ValueError):
            team.run(0, Variant(notes=False))
        controls = [instructions(r, Variant(angles=False,scoped=False,notes=False), findings,
                                 None, p["attempts"][0]["report"], {}, 0) for r in ROLES]
        self.assertEqual(len(set(controls)), 1)


if __name__ == "__main__":
    unittest.main()
