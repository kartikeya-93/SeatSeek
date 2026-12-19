"""Check that a palette mismatch requires agreement between the color cues."""

import unittest

import numpy as np

from ml.style_ranking import COLORS, UPHOLSTERY_COLORS, StyleRanker


def color_scores(labels, **scores):
    return np.array([scores.get(color, 0.2) for color in labels])


class StylePaletteTest(unittest.TestCase):
    def test_gray_and_black_can_confirm_the_same_palette(self):
        general = color_scores(COLORS, grey=0.31, black=0.309)
        upholstery = color_scores(UPHOLSTERY_COLORS, black=0.31, grey=0.309)
        self.assertEqual(StyleRanker.confirmed_palette(general, upholstery), "neutral")

    def test_uncertain_or_conflicting_palettes_stay_unclassified(self):
        general = color_scores(COLORS, red=0.31, pink=0.309)
        self.assertEqual(StyleRanker.confirmed_palette(
            general, color_scores(UPHOLSTERY_COLORS, red=0.31),
        ), "saturated")
        for upholstery in (
            color_scores(UPHOLSTERY_COLORS, grey=0.31),
            color_scores(UPHOLSTERY_COLORS, red=0.31, brown=0.307),
            color_scores(UPHOLSTERY_COLORS, cream=0.31),
        ):
            with self.subTest(upholstery=upholstery):
                self.assertIsNone(StyleRanker.confirmed_palette(general, upholstery))
