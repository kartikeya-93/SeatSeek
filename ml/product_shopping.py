"""Match a product photo to a shopping phrase in the selected category."""

import numpy as np

from ml.clip_embedder import MODEL_CACHE, MODEL_ID, MODEL_REVISION
from ml.product_categories import ProductCategory


CHAIR_PHRASES = (
    "white plastic chair",
    "white upholstered accent chair",
    "cream boucle armchair",
    "beige fabric lounge chair",
    "grey fabric armchair",
    "green velvet accent chair",
    "olive green swivel chair",
    "blue velvet accent chair",
    "brown leather lounge chair",
    "brown leather sling chair",
    "black leather office chair",
    "black mesh office chair",
    "wooden dining chair",
    "oak dining chair",
    "wooden dining chair with a woven seat",
    "wooden rocking chair",
    "walnut lounge chair",
    "rattan accent chair",
    "folding metal chair",
    "upholstered swivel chair",
    "metal outdoor chair",
    "plastic outdoor chair",
)


SOFA_PHRASES = (
    "brown leather two seater sofa",
    "cognac leather three seater sofa",
    "black leather three seater sofa",
    "beige linen sectional sofa with chaise",
    "grey fabric corner sofa",
    "cream boucle sofa",
    "olive green velvet loveseat",
    "blue velvet sofa",
    "curved fabric sofa",
    "wooden frame sofa with cushions",
)

SHOPPING_PHRASES = {
    ProductCategory.CHAIR: CHAIR_PHRASES,
    ProductCategory.SOFA: SOFA_PHRASES,
}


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
        self.embeddings = {}
        with torch.inference_mode():
            for category, phrases in SHOPPING_PHRASES.items():
                prompts = [f"a product photo of a {phrase}" for phrase in phrases]
                inputs = tokenizer(prompts, padding=True, return_tensors="pt")
                features = model(**inputs).text_embeds.float()
                self.embeddings[category] = torch.nn.functional.normalize(features, dim=1).numpy()

    def phrase(self, image_embedding: np.ndarray, category: ProductCategory) -> str:
        scores = self.embeddings[category] @ image_embedding
        return SHOPPING_PHRASES[category][int(scores.argmax())]
