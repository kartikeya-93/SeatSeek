"""Match a chair photo to a short shopping phrase with CLIP."""

import numpy as np

from ml.clip_embedder import MODEL_CACHE, MODEL_ID, MODEL_REVISION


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


class ChairShopping:
    def __init__(self):
        import torch
        from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

        tokenizer = CLIPTokenizerFast.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE,
        )
        model = CLIPTextModelWithProjection.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE, use_safetensors=False,
        ).eval()
        prompts = [f"a product photo of a {phrase}" for phrase in CHAIR_PHRASES]
        inputs = tokenizer(prompts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            features = model(**inputs).text_embeds.float()
            self.embeddings = torch.nn.functional.normalize(features, dim=1).numpy()

    def phrase(self, image_embedding: np.ndarray) -> str:
        scores = self.embeddings @ image_embedding
        return CHAIR_PHRASES[int(scores.argmax())]
