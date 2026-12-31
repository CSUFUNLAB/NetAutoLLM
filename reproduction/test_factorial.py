"""Exercise all four prompt conditions without a GPU or model weights."""
import json
import unittest

from dual_pool import Library
from link_profile import aggregate, describe
from panel import COMMON, FACTORIAL, Panel, ROLES, VIEWS, offices
from panel_tools import streams
from test_panel import Fixed, telemetry


class FactorialChecks(unittest.TestCase):
    def setUp(self):
        raw = telemetry()
        lib = Library()
        self.desks = desks = offices(lib)
        self.facts = {r:d.measure(streams(raw)) for r,d in desks.items()}
        self.notes = {r:d.retrieve(self.facts[r]) for r,d in desks.items()}
        self.messages = {}
        record = dict(id="never_show_id", source=dict(task="test", nodes={}, edges=[],
                         windows=json.dumps(raw).encode(), profile=describe(aggregate(raw))))
        for name, mode in FACTORIAL.items():
            model = Fixed()
            team = Panel(model, lib, record, 0, desks, mode)
            prediction = team.run(0)
            self.assertEqual(len(prediction["attempts"]), 2)
            prompts = [x[1][0] for x in model.calls if x[0].startswith("analyst_")]
            self.assertEqual(len(prompts), 6)
            self.assertNotIn(record["id"], str(prompts))
            self.messages[name] = [dict(zip(ROLES, prompts[i:i+3])) for i in (0,3)]

    def test_only_instruction_changes_with_angle(self):
        for a,b in (("A","B"),("C","D")):
            for turn in (0,1):
                for r in ROLES:
                    x = self.messages[a][turn][r]
                    y = self.messages[b][turn][r]
                    self.assertEqual(x[1], y[1])
                    self.assertTrue(x[0]["content"].startswith(COMMON))
                    self.assertTrue(y[0]["content"].startswith(VIEWS[r]))
                    self.assertEqual(x[0]["content"][len(COMMON):], y[0]["content"][len(VIEWS[r]):])

    def test_access_and_round_boundaries(self):
        for name, turns in self.messages.items():
            shared = name in ("A","B")
            for turn, messages in enumerate(turns):
                for role, (sys,msg) in messages.items():
                    for other in ROLES:
                        owns = role == other
                        self.assertEqual(self.notes[other]["note"] in sys["content"], owns or shared)
                        self.assertEqual(self.facts[other].text in msg["content"], owns or shared or turn==1)
                    self.assertNotIn("votes", msg["content"])
        for i in (0, 1):
            self.assertEqual(len(set(map(str, self.messages["A"][i].values()))), 1)
            self.assertEqual(len(set(map(str, self.messages["C"][i].values()))), 3)


if __name__ == "__main__":
    unittest.main()
