"""Rank seating matches by CLIP color, shape, and frame cues."""

from collections.abc import Callable

import numpy as np


COLORS = (
    "white", "beige", "grey", "black", "brown", "orange",
    "red", "yellow", "green", "blue", "purple", "pink",
)
COLOR_PROMPTS = (
    "a studio product photo of {color} seating furniture",
    "a photo of a {color} upholstered seat",
    "an interior photograph of a {color} chair or sofa",
)
SHAPES = (
    ("a rounded back", "a straight angular back"),
    ("rounded padded arms", "straight square arms"),
    ("an exposed frame with open sides", "a fully upholstered frame"),
    ("a tufted back", "a smooth plain back"),
)
SHAPE_PROMPTS = (
    "a product photo of upholstered seating with {feature}",
    "a photo of a chair or sofa with {feature}",
)
FRAME_FEATURES = ("an exposed tubular frame", "a solid wooden frame", "a fully upholstered frame")
FRAME_PROMPT = "a product photo of seating furniture with {feature}"
# CLIP similarities are ranking signals. Keep close scores from turning into stated traits.
COLOR_MARGIN = 0.004
SHAPE_MARGIN = 0.012
FRAME_MARGIN = 0.012
COLOR_WEIGHT = 0.05
SHAPE_WEIGHT = 0.01
FRAME_WEIGHT = 0.025


class StyleRanker:
    def __init__(self, encode: Callable[[list[str]], np.ndarray]):
        colors = encode([prompt.format(color=color) for color in COLORS for prompt in COLOR_PROMPTS])
        self.color_vectors = colors.reshape(len(COLORS), len(COLOR_PROMPTS), -1).mean(axis=1)
        shapes = encode([
            prompt.format(feature=feature)
            for pair in SHAPES for feature in pair for prompt in SHAPE_PROMPTS
        ]).reshape(len(SHAPES), 2, len(SHAPE_PROMPTS), -1).mean(axis=2)
        self.shape_directions = shapes[:, 0] - shapes[:, 1]
        self.frame_vectors = encode([FRAME_PROMPT.format(feature=feature) for feature in FRAME_FEATURES])

    def rank(self, reference: np.ndarray, matches: list[dict]) -> list[dict]:
        embeddings = np.asarray([reference, *(match["embedding"] for match in matches)], dtype=np.float32)
        colors = [self.color(scores) for scores in embeddings @ self.color_vectors.T]
        shapes = embeddings @ self.shape_directions.T
        tubular = self.tubular_frames(embeddings)

        ranked = []
        for index, match in enumerate(matches, start=1):
            score = match["similarity"]
            reasons = []
            if colors[0] is not None and colors[0] == colors[index]:
                score += COLOR_WEIGHT
                reasons.append(f"Similar {colors[0]} color")

            shape = self.shared_shape(shapes[0], shapes[index])
            if tubular[0] and tubular[index]:
                score += FRAME_WEIGHT
                reasons.append("Exposed tubular frame")
            elif shape is not None:
                score += SHAPE_WEIGHT
                reasons.append(shape)

            ranked.append((score, {**match, "style_reasons": reasons} if reasons else match))

        return [match for _, match in sorted(ranked, key=lambda entry: entry[0], reverse=True)]

    def tubular_frames(self, embeddings: np.ndarray) -> np.ndarray:
        scores = embeddings @ self.frame_vectors.T
        return scores[:, 0] - scores[:, 1:].max(axis=1) >= FRAME_MARGIN

    @staticmethod
    def color(scores: np.ndarray) -> str | None:
        runner_up, best = np.argsort(scores)[-2:]
        if scores[best] - scores[runner_up] >= COLOR_MARGIN:
            return COLORS[best]
        return None

    @staticmethod
    def shared_shape(reference: np.ndarray, candidate: np.ndarray) -> str | None:
        for (positive, negative), left, right in zip(SHAPES, reference, candidate, strict=True):
            if min(left, right) >= SHAPE_MARGIN:
                return positive.removeprefix("a ").removeprefix("an ").capitalize()
            if max(left, right) <= -SHAPE_MARGIN:
                return negative.removeprefix("a ").removeprefix("an ").capitalize()
        return None
