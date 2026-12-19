"""Match a product photo to a shopping phrase in the selected category."""

import numpy as np

from ml.clip_embedder import MODEL_CACHE, MODEL_ID, MODEL_REVISION
from ml.product_categories import ProductCategory
from ml.style_ranking import COLORS, StyleRanker


CHAIR_STYLES = {
    "white plastic chair": ("with a molded seat", "with wooden legs"),
    "white upholstered accent chair": ("with a rounded back", "with tapered wooden legs"),
    "upholstered dining chair": ("with a slim straight back", "with a button-tufted back"),
    "cream boucle armchair": ("with a rounded back and wooden legs", "with a barrel back"),
    "beige fabric lounge chair": ("with wooden armrests", "with a reclined back"),
    "grey fabric armchair": ("with wide padded arms", "with tapered wooden legs"),
    "green velvet accent chair": ("with a curved back", "with brass legs"),
    "olive green upholstered armchair with a rounded back": (),
    "olive green upholstered armchair with padded arms and a rounded back": (),
    "olive green swivel chair": ("with a rounded back", "with a round swivel base"),
    "blue velvet accent chair": ("with channel tufting", "with tapered legs"),
    "upholstered accent chair with loose cushions": (),
    "folding sling chair with a wooden frame": (),
    "brown leather lounge chair": ("with a low-profile wooden frame", "with wooden armrests and tapered legs", "with a black metal frame"),
    "brown leather sling chair": ("with a tubular frame", "with a black steel frame"),
    "rust upholstered armchair with an exposed tubular frame": (),
    "black leather office chair": ("with a high back", "with padded armrests"),
    "black mesh office chair": ("with a headrest", "with adjustable armrests"),
    "wooden dining chair": ("with a slatted back", "with a padded seat"),
    "oak dining chair": ("with a spindle back", "with a woven seat"),
    "wooden dining chair with a woven seat": ("and a curved spindle back", "and tapered wooden legs"),
    "wooden rocking chair": ("with a slatted back", "with padded cushions"),
    "walnut lounge chair": ("with rust fabric cushions", "with open wooden arms", "with a low-profile wooden frame"),
    "rattan accent chair": ("with a curved back", "with a padded seat"),
    "folding metal chair": ("with a padded seat", "with a slatted back"),
    "upholstered swivel chair": ("with a rounded back", "with a round base"),
    "metal outdoor chair": ("with a mesh seat", "with a slatted back"),
    "plastic outdoor chair": ("with wide armrests", "with a slatted back"),
}


ARMLESS_SOFA = "black armless sofa with a straight back"
ARMLESS_SOFA_CONTRASTS = (
    ("an armless upholstered sofa", "an upholstered sofa with raised arms at both ends"),
    ("an armless bench-style sofa with a straight back", "a sofa with arms and a straight back"),
)
ARMLESS_SOFA_MARGIN = 0.008

BUTTON_TUFTING_CONTRASTS = (
    ("a {item} with button tufting and diamond-shaped stitching", "a {item} with stitching but no visible buttons"),
    ("a {item} with buttons sewn into the backrest", "a {item} with an unadorned upholstered backrest"),
    ("a Chesterfield {item} with upholstered buttons", "a {item} with seams instead of buttons"),
)


SOFA_STYLES = {
    "brown leather two seater sofa": ("with sloping arms", "with tapered wooden legs", "with sloping arms and tapered wooden legs"),
    "cognac leather three seater sofa": ("with wide square arms", "with short wooden legs", "with wide square arms and short wooden legs"),
    "black leather three seater sofa": ("with padded square arms", "with a high back", "with loose back cushions"),
    ARMLESS_SOFA: (),
    "dark brown button-tufted sectional sofa": ("with an L-shaped layout",),
    "beige L-shaped sectional sofa": ("with a chaise and loose cushions", "with wide upholstered arms"),
    "grey fabric corner sofa": ("with a chaise lounge", "with loose back cushions"),
    "cream boucle sofa": ("with a curved back", "with rounded arms"),
    "olive green velvet loveseat": ("with a channel tufted back", "with brass legs", "with a channel tufted back and brass legs"),
    "blue velvet sofa": ("with a button tufted back", "with tapered legs"),
    "curved fabric sofa": ("with rounded arms", "with a low back"),
    "wooden frame sofa with cushions": ("and open wooden arms", "and tapered wooden legs"),
}

SHOPPING_STYLES = {
    ProductCategory.CHAIR: CHAIR_STYLES,
    ProductCategory.SOFA: SOFA_STYLES,
}

STYLE_NOUNS = {
    ProductCategory.CHAIR: "armchair",
    ProductCategory.SOFA: "sofa",
}

# These details can describe either category without assuming a seat count or mechanism.
SHARED_STYLES = (
    "olive green upholstered {product} with padded arms and a rounded back",
    "olive green upholstered {product} with a rounded back",
    "cream upholstered {product} with a rounded back and padded arms",
    "beige upholstered {product} with rounded arms and loose cushions",
    "grey upholstered {product} with padded arms",
    "blue upholstered {product} with a tufted back",
    "brown leather {product} with an open frame",
    "brown leather {product} with tapered wooden legs and sloping arms",
    "black leather {product} with padded square arms",
    "red upholstered {product} with a rounded wraparound back",
    "red upholstered {product} with loose cushions",
    "rust upholstered {product} with open arms",
    "rust upholstered {product} with an exposed tubular frame",
)
STYLE_TRANSFER_MARGIN = 0.025
COLOR_FAMILIES = {
    "olive green": {"green"},
    "dark brown": {"brown"},
    "cream": {"white", "beige"},
    "cognac": {"brown", "orange"},
    "rust": {"brown", "orange", "red"},
}


def apply_reference_color(phrase: str, color: str | None) -> str:
    if color is None:
        return phrase
    for prefix, colors in COLOR_FAMILIES.items():
        if phrase.startswith(f"{prefix} "):
            return phrase if color in colors else f"{color} {phrase[len(prefix) + 1:]}"
    first_word, _, details = phrase.partition(" ")
    if first_word in COLORS:
        return f"{color} {details}"
    if color == "brown" and first_word in {"wooden", "oak", "walnut", "rattan"}:
        return phrase
    return f"{color} {phrase}"


def has_button_tufting(scores: np.ndarray) -> bool:
    diamond_stitching, sewn_buttons, chesterfield = scores
    # Diamond patterns alone can come from seams.
    if chesterfield < 0.002:
        return False
    return bool(diamond_stitching >= 0.012 or (sewn_buttons >= 0.002 and chesterfield >= 0.015))


class ProductShopping:
    def __init__(self):
        import torch
        from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

        tokenizer = CLIPTokenizerFast.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE,
        )
        model = CLIPTextModelWithProjection.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE, use_safetensors=False,
        ).eval()

        def encode(prompts: list[str]) -> np.ndarray:
            batches = []
            with torch.inference_mode():
                for start in range(0, len(prompts), 32):
                    inputs = tokenizer(prompts[start:start + 32], padding=True, return_tensors="pt")
                    features = model(**inputs).text_embeds.float()
                    batches.append(torch.nn.functional.normalize(features, dim=1).numpy())
            return np.concatenate(batches)

        self.phrases = {}
        self.embeddings = {}
        self.style_offsets = {}
        self.tubular_phrases = {}
        for category, styles in SHOPPING_STYLES.items():
            phrases = []
            offsets = [0]
            for base, details in styles.items():
                phrases.append(base)
                phrases.extend(f"{base} {detail}" for detail in details)
                offsets.append(len(phrases))

            self.phrases[category] = phrases
            self.embeddings[category] = encode([f"a product photo of a {phrase}" for phrase in phrases])
            self.style_offsets[category] = offsets
            self.tubular_phrases[category] = np.array(["tubular frame" in phrase for phrase in phrases])

        self.shared_style_embeddings = {
            category: encode([f"a product photo of a {style.format(product=noun)}" for style in SHARED_STYLES])
            for category, noun in STYLE_NOUNS.items()
        }
        self.tubular_shared_styles = np.array(["tubular frame" in style for style in SHARED_STYLES])
        self.armless_sofa_index = self.phrases[ProductCategory.SOFA].index(ARMLESS_SOFA)
        armless = encode([f"a product photo of {phrase}" for pair in ARMLESS_SOFA_CONTRASTS for phrase in pair])
        self.armless_sofa_directions = armless[::2] - armless[1::2]
        tufting = encode([
            f"a photo of {phrase.format(item=noun)}"
            for noun in STYLE_NOUNS.values()
            for pair in BUTTON_TUFTING_CONTRASTS
            for phrase in pair
        ]).reshape(len(STYLE_NOUNS), len(BUTTON_TUFTING_CONTRASTS), 2, -1)
        self.tufting_directions = (tufting[:, :, 0] - tufting[:, :, 1]).mean(axis=0)
        self.style_ranker = StyleRanker(encode)

    def phrase(self, image_embedding: np.ndarray, category: ProductCategory) -> str:
        scores = self.embeddings[category] @ image_embedding
        if category == ProductCategory.SOFA and (self.armless_sofa_directions @ image_embedding).min() < ARMLESS_SOFA_MARGIN:
            scores[self.armless_sofa_index] = -np.inf
        tubular = self.style_ranker.tubular_frames(image_embedding[None, :])[0]
        if not tubular:
            scores[self.tubular_phrases[category]] = -np.inf
        offsets = self.style_offsets[category]
        # Rank the base styles first, then compare the best style with its more detailed descriptions.
        best_style = int(scores[offsets[:-1]].argmax())
        start, stop = offsets[best_style:best_style + 2]
        best_phrase = start + int(scores[start:stop].argmax())
        product = STYLE_NOUNS.get(category)
        if product is None:
            return self.phrases[category][best_phrase]

        # A description can fit the reference photo better when scored with its original furniture type.
        # Transfer its visual details to the requested category when the difference is clear.
        style_scores = {kind: vectors @ image_embedding for kind, vectors in self.shared_style_embeddings.items()}
        if not tubular:
            for candidates in style_scores.values():
                candidates[self.tubular_shared_styles] = -np.inf
        source_category = max(style_scores, key=lambda kind: style_scores[kind].max())
        source_scores = style_scores[source_category]
        style_index = int(source_scores.argmax())
        score_gap = source_scores[style_index] - scores[best_phrase]
        phrase = self.phrases[category][best_phrase]
        if source_category != category and score_gap >= STYLE_TRANSFER_MARGIN:
            phrase = SHARED_STYLES[style_index].format(product=product)

        # Compare upholstery features before moving a detail to the selected furniture type.
        if "button tufted" not in phrase.replace("-", " ") and has_button_tufting(self.tufting_directions @ image_embedding):
            product = "sectional sofa" if "sectional sofa" in phrase else product
            phrase = f"upholstered {product} with a button-tufted back"

        return apply_reference_color(phrase, self.style_ranker.confirmed_color(image_embedding))
