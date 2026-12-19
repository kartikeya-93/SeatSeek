"""Rank seating matches by CLIP color, shape, and frame cues."""

from collections.abc import Callable

import numpy as np

from ml.product_categories import ProductCategory


COLORS = (
    "white", "beige", "grey", "black", "brown", "orange",
    "red", "yellow", "green", "blue", "purple", "pink",
)
COLOR_PROMPTS = (
    "a studio product photo of {color} seating furniture",
    "a photo of a {color} upholstered seat",
    "an interior photograph of a {color} chair or sofa",
)
UPHOLSTERY_COLORS = (*COLORS, "cream")
COLOR_PALETTES = {
    "neutral": {"white", "grey", "black"},
    "saturated": {"orange", "red", "yellow", "green", "blue", "purple", "pink"},
}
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
SLIM_BASE_PROMPTS = (
    ("an exposed thin metal wire base", "a covered base with short bulky feet"),
    ("thin exposed metal legs", "a skirted or upholstered base"),
)
# CLIP similarities are ranking signals. Keep close scores from turning into stated traits.
COLOR_MARGIN = 0.004
PALETTE_MARGIN = 0.006
SHAPE_MARGIN = 0.012
FRAME_MARGIN = 0.012
COLOR_WEIGHT = 0.05
PALETTE_MISMATCH_WEIGHT = 0.035
FRAME_PALETTE_MISMATCH_WEIGHT = 0.012
SHAPE_WEIGHT = 0.01
FRAME_WEIGHT = 0.025
SLIM_BASE_WEIGHT = 0.035


class StyleRanker:
    def __init__(self, encode: Callable[[list[str]], np.ndarray]):
        colors = encode([prompt.format(color=color) for color in COLORS for prompt in COLOR_PROMPTS])
        self.color_vectors = colors.reshape(len(COLORS), len(COLOR_PROMPTS), -1).mean(axis=1)
        self.upholstery_colors = encode([
            f"a product photo of upholstered seating with {color} upholstery"
            for color in UPHOLSTERY_COLORS
        ])
        shapes = encode([
            prompt.format(feature=feature)
            for pair in SHAPES for feature in pair for prompt in SHAPE_PROMPTS
        ]).reshape(len(SHAPES), 2, len(SHAPE_PROMPTS), -1).mean(axis=2)
        self.shape_directions = shapes[:, 0] - shapes[:, 1]
        self.frame_vectors = encode([FRAME_PROMPT.format(feature=feature) for feature in FRAME_FEATURES])
        bases = encode([FRAME_PROMPT.format(feature=feature) for pair in SLIM_BASE_PROMPTS for feature in pair])
        self.slim_base_direction = (bases[::2] - bases[1::2]).mean(axis=0)

    def rank(self, reference: np.ndarray, matches: list[dict], *, category: ProductCategory) -> list[dict]:
        embeddings = np.asarray([reference, *(match["embedding"] for match in matches)], dtype=np.float32)
        color_scores = embeddings @ self.color_vectors.T
        upholstery_scores = embeddings @ self.upholstery_colors.T
        colors = [self.color(scores) for scores in color_scores]
        palettes = [
            self.confirmed_palette(general, upholstery)
            for general, upholstery in zip(color_scores, upholstery_scores, strict=True)
        ]
        shapes = embeddings @ self.shape_directions.T
        tubular = self.tubular_frames(embeddings)
        slim_bases = embeddings @ self.slim_base_direction >= SHAPE_MARGIN

        ranked = []
        for index, match in enumerate(matches, start=1):
            score = match["similarity"]
            reasons = []
            if colors[0] is not None and colors[0] == colors[index]:
                score += COLOR_WEIGHT
                reasons.append(f"Similar {colors[0]} color")

            tubular_match = tubular[0] and tubular[index]
            # Slim legs are common across chairs. This cue distinguishes sofa silhouettes better.
            slim_base_match = category == ProductCategory.SOFA and slim_bases[0] and slim_bases[index]
            if tubular_match:
                score += FRAME_WEIGHT
                reasons.append("Exposed tubular frame")
            elif slim_base_match:
                score += SLIM_BASE_WEIGHT
                reasons.append("Slim exposed base")
            elif (shape := self.shared_shape(shapes[0], shapes[index])) is not None:
                score += SHAPE_WEIGHT
                reasons.append(shape)

            if palettes[0] is not None and palettes[index] is not None and palettes[0] != palettes[index]:
                score -= FRAME_PALETTE_MISMATCH_WEIGHT if tubular_match or slim_base_match else PALETTE_MISMATCH_WEIGHT

            ranked.append((score, {**match, "style_reasons": reasons} if reasons else match))

        return [match for _, match in sorted(ranked, key=lambda entry: entry[0], reverse=True)]

    def tubular_frames(self, embeddings: np.ndarray) -> np.ndarray:
        scores = embeddings @ self.frame_vectors.T
        return scores[:, 0] - scores[:, 1:].max(axis=1) >= FRAME_MARGIN

    def confirmed_color(self, embedding: np.ndarray) -> str | None:
        general = self.color(self.color_vectors @ embedding)
        upholstery = self.color(self.upholstery_colors @ embedding, UPHOLSTERY_COLORS)
        return general if general == upholstery else None

    @classmethod
    def confirmed_palette(cls, general: np.ndarray, upholstery: np.ndarray) -> str | None:
        palette = cls.palette(general, COLORS)
        return palette if palette == cls.palette(upholstery, UPHOLSTERY_COLORS) else None

    @staticmethod
    def palette(scores: np.ndarray, labels: tuple[str, ...]) -> str | None:
        best = int(scores.argmax())
        for palette, colors in COLOR_PALETTES.items():
            if labels[best] in colors:
                outside = max(score for score, color in zip(scores, labels, strict=True) if color not in colors)
                if scores[best] - outside >= PALETTE_MARGIN:
                    return palette
        return None

    @staticmethod
    def color(scores: np.ndarray, labels: tuple[str, ...] = COLORS) -> str | None:
        runner_up, best = np.argsort(scores)[-2:]
        if scores[best] - scores[runner_up] >= COLOR_MARGIN:
            return labels[best]
        return None

    @staticmethod
    def shared_shape(reference: np.ndarray, candidate: np.ndarray) -> str | None:
        for (positive, negative), left, right in zip(SHAPES, reference, candidate, strict=True):
            if min(left, right) >= SHAPE_MARGIN:
                return positive.removeprefix("a ").removeprefix("an ").capitalize()
            if max(left, right) <= -SHAPE_MARGIN:
                return negative.removeprefix("a ").removeprefix("an ").capitalize()
        return None
