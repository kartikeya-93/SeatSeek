"""Regression checks for requiring visible button-tufting cues."""

import unittest

import numpy as np

from ml.product_shopping import has_button_tufting


class ShoppingTuftingTest(unittest.TestCase):
    def test_accepts_diamond_stitching_or_two_agreeing_cues(self):
        self.assertTrue(has_button_tufting(np.array([0.016, -0.019, 0.006])))
        self.assertTrue(has_button_tufting(np.array([0.001, 0.004, 0.024])))

    def test_ignores_weak_and_conflicting_cues(self):
        for scores in (
            [-0.009, -0.016, -0.017],
            [0.009, -0.022, 0.030],
            [0.001, 0.004, 0.005],
            [0.019, -0.003, -0.038],
        ):
            with self.subTest(scores=scores):
                self.assertFalse(has_button_tufting(np.array(scores)))
