import unittest

from closed_set import BALANCED
from link_profile import aggregate, describe
from symptoms import flag, prompt, rule, symptoms
from signal_check import fit, impurity, train_fold
from collections import Counter


class LinkTests(unittest.TestCase):
    def test_clock_shift(self):
        # Two receivers disagree by over an hour. Only one connection actually ends early.
        w = [[sink, sink+i, sink, t, {"kbps": 100}]
             for sink in (3, 21) for i in (1, 2, 3)
             for t in range(0, 50 if (sink, i) == (3, 2) else 150, 10)]
        self.assertEqual(describe(aggregate(w))["early"], 100)
        shifted = [[n, a, b, t + (4920 if n == 3 else 0), x] for n, a, b, t, x in w]
        self.assertEqual(aggregate(w), aggregate(shifted))
        self.assertIsNone(describe(aggregate([r for r in w if r[1] == 5]))["early"])

    def test_rtt_spike(self):
        w = [[1, 1, 3, t, {"rtt": v, "kbps": 20}] for t, v in enumerate(
             [10, 11, 9, 3000, 1, 0, 111, 110, 109])]
        self.assertEqual(describe(aggregate(w))["rtt_gain"], 100)
        self.assertIsNone(describe(aggregate(w[:3]))["rtt_gain"])
        with self.assertRaises(ValueError):
            aggregate(w + w[:1])

    def test_flags_are_independent_of_metadata(self):
        p = dict(max_p95=50000, typical=200, rtt_gain=350, early=0, loss=None)
        self.assertIsNone(flag(None, 10))
        self.assertEqual(rule(symptoms(p)), 4)
        self.assertEqual(rule(symptoms(dict(p, early=90))), 1)
        for order in BALANCED:
            self.assertEqual(prompt(p, order), prompt(dict(p, id="private", faults=["test"]), order))

    def test_no_fold_overlap(self):
        data = [dict(id=i, roots=r) for i, r in enumerate(([1], [2, 3], [1, 2], [], []))]
        self.assertEqual([r["id"] for r in train_fold(data, data[2])], [3, 4])
        self.assertNotIn(data[3], train_fold(data, data[3]))
        self.assertEqual(impurity(Counter([0, 0, 1, 1])), 2)
        self.assertEqual(fit([([1], 0), ([3], 1)]), (0, 2., 0, 1))


if __name__ == "__main__":
    unittest.main()
