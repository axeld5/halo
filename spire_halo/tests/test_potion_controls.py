"""Regression tests for the frozen development comparison."""

import csv
import unittest

from spire_halo.evaluation.potion_controls import PANEL, summarize


class PotionControlsTest(unittest.TestCase):
    def setUp(self):
        with PANEL.open(encoding="utf-8") as stream:
            self.rows = list(csv.DictReader(stream))

    def test_paired_counts(self):
        arms = summarize(self.rows)
        self.assertEqual(arms["whitecircle"]["matches"], 442)
        self.assertEqual(arms["parent"]["matches"], 431)
        self.assertEqual((arms["parent"]["gains"], arms["parent"]["losses"]), (13, 2))
        self.assertEqual((arms["engine"]["matches"], arms["engine"]["exact_uses"]), (399, 6))
        self.assertEqual((arms["conserve"]["gains"], arms["conserve"]["losses"]), (3, 4))
        self.assertEqual(arms["whitecircle"]["exact_uses"], 4)
        for arm in arms.values():
            self.assertEqual(sum(arm["net_by_game"]), arm["gains"] - arm["losses"])
            self.assertEqual(arm["matches"] + sum(arm["net_by_game"]), 442)

    def test_reject_duplicate(self):
        self.rows[1] = self.rows[0]
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize(self.rows)

    def test_reject_conflicting_type(self):
        row = self.rows[0]
        row["parent"] = ("A" if row["teacher"][0] == "P" else "P") + row["teacher"][1]
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            summarize(self.rows)
