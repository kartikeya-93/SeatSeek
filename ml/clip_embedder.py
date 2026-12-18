"""Encode image files with the pretrained CLIP ViT-B/32 vision tower."""

from collections.abc import Callable, Sequence
import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
DEFAULT_MODEL_CACHE = Path(__file__).resolve().parents[1] / "data" / "huggingface" / "hub"
MODEL_CACHE = Path(os.environ.get("SEATSEEK_MODEL_CACHE", DEFAULT_MODEL_CACHE))
EMBEDDING_DIMENSION = 512
logger = logging.getLogger(__name__)


def prepare_rgb_image(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


def resolve_device(device: str) -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode_image_files(
    paths: Sequence[Path], batch_size: int, dimensions: int,
    encode_batch: Callable[[Sequence[Image.Image]], np.ndarray],
) -> np.ndarray:
    if not paths or batch_size < 1:
        raise ValueError("Provide at least one image and use a positive batch size.")

    embeddings = np.empty((len(paths), dimensions), dtype=np.float32)
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start : start + batch_size]:
            try:
                with Image.open(path) as image:
                    images.append(prepare_rgb_image(image))
            except OSError as error:
                raise ValueError(f"Could not decode {path}") from error

        embeddings[start : start + len(images)] = encode_batch(images)
        if start // batch_size % 10 == 0 or start + len(images) == len(paths):
            logger.info("Embedded %d of %d images", start + len(images), len(paths))

    return embeddings


class ClipEmbedder:
    def __init__(self, device: str = "auto"):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.device = torch.device(resolve_device(device))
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
        return encode_image_files(paths, batch_size, EMBEDDING_DIMENSION, self.encode_rgb_images)

    def encode_rgb_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        with self.torch.inference_mode():
            features = self.model(pixel_values=pixels).image_embeds.float()
            normalized = self.torch.nn.functional.normalize(features, dim=1)
        return normalized.cpu().numpy()
