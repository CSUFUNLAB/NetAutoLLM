import json
import unittest

from dual_pool import Library
from link_profile import aggregate, describe
from panel import COMMON, FACTORIAL, Panel, ROLES, VIEWS, offices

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

class PanelTest(unittest.TestCase):
    def test_blind_review(self):
        raw = telemetry()
        lib = Library()
        record = dict(id="secret_id", source=dict(task="test", nodes={}, edges=[],
                      windows=json.dumps(raw).encode(), profile=describe(aggregate(raw))))
        for key, mode in FACTORIAL.items():
            model = Fixed()
            team = Panel(model, lib, record, 0, offices(lib), mode)
            result = team.run(0)
            self.assertEqual(result["status"], "abstain")
            self.assertEqual(len(result["attempts"]), 2)
            reviews = [p[0] for role, p in model.calls if role.startswith("analyst_")]
            self.assertEqual(len(reviews), 6)
            self.assertNotIn(record["id"], str(reviews))
            for role, (system, user) in zip(ROLES, reviews):
                prefix = VIEWS[role] if key in "BD" else COMMON
                self.assertTrue(system["content"].startswith(prefix))
                self.assertEqual("专项观测" in user["content"], key in "CD")
