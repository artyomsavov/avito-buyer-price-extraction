"""Run python -m unittest -v. No competition files or GPU required."""
import unittest
import numpy as np

from src.extractor import rich
from src.inference import evaluate
from src.postprocess import fix
from src.preprocessing import price_forms
from src.ensemble import partitions


class TestSolution(unittest.TestCase):
    def test_speakers_and_offsets(self):
        row = {"m": [{"side": True, "text": "За 14 тысяч отдам"},
                     {"side": False, "text": "За 12,5к заберу? <PHONE-#29>"}]}
        self.assertEqual(rich(row), [(1, 3, 8, "12,5к")])

    def test_exact_f1(self):
        truth = np.tile(["13 тысяч", "NONE", "8к", "шесть сотен", "NONE"], 4)
        pred = np.tile(["13 тысяч", "1 лям", "8.5к", "NONE", "NONE"], 4)
        self.assertEqual(evaluate(pred, truth, np.repeat(np.arange(4), 5),
                                  np.ones(20, bool))["Macro-F1"], 0.333333)

    def test_boundaries_and_negative(self):
        self.assertEqual(fix(["Дам 62  000₽"], "000₽"), "62  000₽")
        self.assertEqual(fix(["За 700 не интересно"], "700"), "NONE")
        self.assertEqual(fix(["За 700 заберу"], "700"), "700")

    def test_forms_ignore_heldout_targets(self):
        rows = [{"m": [{"text": "15 тыс."}]} for _ in range(7)]
        spans = [(i, 0, 0, 6, "15 тыс") for i in range(7)]
        fold = np.array([0, 1, 2, 3, 4, -1, -2])
        y = np.array(["15 тыс."] * 7)
        expected = price_forms(rows, spans, fold, y)
        y[fold < 0] = "NONE"
        np.testing.assert_array_equal(expected, price_forms(rows, spans, fold, y))
        self.assertEqual(expected[-1], "15 тыс.")

    def test_calibration_splits(self):
        folds = np.repeat([0, 1, 2, 3, 4, -1, -2], 3)
        seen = np.zeros(len(folds), int)
        for train, ev in partitions(folds, np.arange(len(folds)) % 3):
            self.assertFalse(np.any(train & ev))
            self.assertTrue(np.all(folds[train] >= 0))
            seen += ev
        np.testing.assert_array_equal(seen, np.ones_like(seen))
