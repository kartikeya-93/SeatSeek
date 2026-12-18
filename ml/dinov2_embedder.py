"""Extract normalized CLS embeddings from pretrained DINOv2-Small."""

from collections.abc import Sequence
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from ml.clip_embedder import MODEL_CACHE, encode_image_files, resolve_device


MODEL_ID = "facebook/dinov2-small"
MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
logger = logging.getLogger(__name__)


class Dinov2Embedder:
    def __init__(self, device: str = "auto"):
        import torch
        from transformers import AutoImageProcessor, Dinov2Model

        self.device = torch.device(resolve_device(device))
        self.torch = torch
        logger.info("Loading %s on %s", MODEL_ID, self.device)
        self.processor = AutoImageProcessor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE, use_fast=False,
        )
        model = Dinov2Model.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, cache_dir=MODEL_CACHE, use_safetensors=True,
        )
        self.model = model.to(self.device).eval()

    def encode(self, paths: Sequence[Path], batch_size: int = 32) -> np.ndarray:
        return encode_image_files(paths, batch_size, self.model.config.hidden_size, self.encode_rgb_images)

    def encode_rgb_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        with self.torch.inference_mode():
            features = self.model(pixel_values=pixels).last_hidden_state[:, 0].float()
            normalized = self.torch.nn.functional.normalize(features, dim=1)
        return normalized.cpu().numpy()
