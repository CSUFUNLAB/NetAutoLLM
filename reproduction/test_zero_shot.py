import unittest
from collections import Counter

from closed_set import BALANCED, OPTIONS, decide, evaluate, prompt
from compare_zero_shot import audit


class ZeroShotTests(unittest.TestCase):
    def test_every_class_occupies_each_position_once(self):
        for column in zip(*BALANCED):
            self.assertEqual(Counter(column), Counter(range(5)))

    def test_letter_bias_cancels(self):
        for true in range(5):
            logits = [[float(cls == true) + 7*(letter == 3) for letter, cls in enumerate(order)]
                      for order in BALANCED]
            winner, votes = decide(logits, BALANCED)
            self.assertEqual(true, winner)
            self.assertEqual(5, len(set(votes)))

    def test_no_id_or_source_in_prompt(self):
        rec = {"id": "PRIVATE", "source": "PRIVATE", "faults": ["PRIVATE"],
               "nodes": {"10": {"kbps": 8}}, "edges": [[10, 11]]}
        text = str(prompt(rec, BALANCED[0]))
        self.assertNotIn("PRIVATE", text)
        self.assertIn("kbps", text)

    def test_closed_metrics(self):
        labels = [{"id": i, "faults": list(k), "roots": []} for i, (k, _) in enumerate(OPTIONS)]
        pred = [dict(row, nodes=[], status="ok", votes=[row["id"]]*5) for row in labels]
        self.assertEqual(evaluate(labels, pred)["macro_recall_5"], 1.)
        self.assertEqual(evaluate(labels, pred)["option_order_changed_prediction"], 0)

    def test_rejected_votes(self):
        self.assertEqual(audit({"faults": ["traffic"], "nodes": [1], "confidence": .9},
                               {3}, .5), "invalid_node")
        self.assertEqual(audit({"faults": [], "nodes": [3], "confidence": .9},
                               {3}, .5), "inconsistent_empty_lists")


if __name__ == "__main__":
    unittest.main()
