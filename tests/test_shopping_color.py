"""Regression checks for adding color to shopping phrases."""

import unittest

import numpy as np

from ml.product_shopping import apply_reference_color
from ml.style_ranking import COLORS, UPHOLSTERY_COLORS, StyleRanker


class ShoppingColorTest(unittest.TestCase):
    def test_adds_or_corrects_color_without_replacing_shape(self):
        self.assertEqual(
            apply_reference_color("upholstered sofa with a rounded back", "red"),
            "red upholstered sofa with a rounded back",
        )
        self.assertEqual(
            apply_reference_color("beige L-shaped sectional sofa with a chaise", "grey"),
            "grey L-shaped sectional sofa with a chaise",
        )

    def test_keeps_compatible_shades_and_unconfirmed_phrases(self):
        for phrase, color in (
            ("olive green upholstered armchair", "green"),
            ("cognac leather sofa", "brown"),
            ("dark brown button-tufted sofa", "brown"),
            ("rust upholstered armchair", "brown"),
            ("wooden dining chair", "brown"),
            ("cream upholstered armchair", None),
        ):
            with self.subTest(phrase=phrase, color=color):
                self.assertEqual(apply_reference_color(phrase, color), phrase)

    def test_conflicting_appearance_and_upholstery_estimates_do_not_add_a_color(self):
        general = np.zeros((len(COLORS), 1))
        upholstery = np.zeros((len(UPHOLSTERY_COLORS), 1))
        general[COLORS.index("green"), 0] = 0.3
        upholstery[UPHOLSTERY_COLORS.index("cream"), 0] = 0.3
        upholstery[UPHOLSTERY_COLORS.index("green"), 0] = 0.28

        def encode(prompts):
            if len(prompts) == len(COLORS) * 3:
                return np.repeat(general, 3, axis=0)
            if len(prompts) == len(UPHOLSTERY_COLORS):
                return upholstery
            return np.zeros((len(prompts), 1))

        ranker = StyleRanker(encode)
        reference = np.ones(1)
        self.assertIsNone(ranker.confirmed_color(reference))
        upholstery[UPHOLSTERY_COLORS.index("green"), 0] = 0.32
        self.assertEqual(ranker.confirmed_color(reference), "green")
