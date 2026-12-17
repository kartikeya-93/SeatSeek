"""Encode image files with the pretrained CLIP ViT-B/32 vision tower."""

from collections.abc import Sequence
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
MODEL_CACHE = Path(__file__).resolve().parents[1] / "data" / "huggingface" / "hub"
EMBEDDING_DIMENSION = 512
logger = logging.getLogger(__name__)


class ClipEmbedder:
    def __init__(self, device: str = "auto"):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        if device == "auto":
            device = "cpu"
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"

        self.device = torch.device(device)
        self.torch = torch
        logger.info("Loading %s on %s", MODEL_ID, self.device)
        self.processor = CLIPImageProcessor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE,
        )
        model = CLIPVisionModelWithProjection.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE, use_safetensors=False,
        )
        self.model = model.to(self.device).eval()

    def encode(self, paths: Sequence[Path], batch_size: int = 32) -> np.ndarray:
        if not paths or batch_size < 1:
            raise ValueError("Provide at least one image and use a positive batch size.")

        embeddings = np.empty((len(paths), EMBEDDING_DIMENSION), dtype=np.float32)
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start : start + batch_size]:
                try:
                    with Image.open(path) as image:
                        images.append(ImageOps.exif_transpose(image).convert("RGB"))
                except OSError as error:
                    raise ValueError(f"Could not decode {path}") from error

            pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
            with self.torch.inference_mode():
                features = self.model(pixel_values=pixels).image_embeds.float()
                normalized = self.torch.nn.functional.normalize(features, dim=1)
            embeddings[start : start + len(images)] = normalized.cpu().numpy()

            if start // batch_size % 10 == 0 or start + len(images) == len(paths):
                logger.info("Embedded %d of %d images", start + len(images), len(paths))

        return embeddings
