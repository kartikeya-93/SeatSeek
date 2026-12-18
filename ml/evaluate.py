"""Run exact cosine retrieval on a held-out Stanford Online Products category."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
import logging
from pathlib import Path

import numpy as np

from ml.clip_embedder import MODEL_ID, MODEL_REVISION, ClipEmbedder
from ml.prepare_data import ProductImage, sample_test_products
from ml.product_categories import ProductCategory


RECALL_CUTOFFS = (1, 5, 10)
DEFAULT_DATASET = Path("data/Stanford_Online_Products")
DEFAULT_OUTPUT = Path("results/clip-vit-b32")
logger = logging.getLogger(__name__)


def evaluate_retrieval(images: list[ProductImage], embeddings: np.ndarray) -> tuple[dict, list[dict]]:
    """Return Recall@K and top-1 misses for L2-normalized vectors in image order."""
    product_counts = Counter(image.product_id for image in images)
    if len(product_counts) < 2 or min(product_counts.values()) < 2:
        raise ValueError("Evaluation requires at least two products and a match for each query.")
    if len({image.image_id for image in images}) != len(images):
        raise ValueError("Image IDs must be unique.")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(images):
        raise ValueError("Expected one embedding per image in manifest order.")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5):
        raise ValueError("Embeddings must be finite unit vectors.")

    product_ids = np.array([image.product_id for image in images])
    hits = dict.fromkeys(RECALL_CUTOFFS, 0)
    failures = []
    for start in range(0, len(images), 128):
        scores = embeddings[start : start + 128] @ embeddings.T
        offsets = np.arange(len(scores))
        scores[offsets, start + offsets] = -np.inf
        # The sample is in image-ID order, so exact ties are deterministic.
        rankings = np.argsort(-scores, axis=1, kind="stable")[:, :-1]

        for offset, ranking in enumerate(rankings):
            query_index = start + offset
            same_product = product_ids[ranking] == product_ids[query_index]
            first_correct_rank = int(np.argmax(same_product)) + 1
            for cutoff in RECALL_CUTOFFS:
                hits[cutoff] += first_correct_rank <= cutoff

            if first_correct_rank > 1:
                correct_index = ranking[first_correct_rank - 1]
                failures.append({
                    "query": asdict(images[query_index]),
                    "first_correct_rank": first_correct_rank,
                    "first_correct_match": asdict(images[correct_index]),
                    "top_matches": [
                        {
                            **asdict(images[match_index]),
                            "similarity": float(np.clip(scores[offset, match_index], -1, 1)),
                        }
                        for match_index in ranking[:max(RECALL_CUTOFFS)]
                    ],
                })

    metrics = {
        "image_count": len(images),
        "product_count": len(product_counts),
        "gallery_size_per_query": len(images) - 1,
        **{f"recall@{cutoff}": count / len(images) for cutoff, count in hits.items()},
        "top_1_miss_count": len(failures),
    }
    return metrics, failures


def run_baseline(
    dataset: Path = DEFAULT_DATASET,
    output: Path | None = None,
    *,
    category: ProductCategory = ProductCategory.CHAIR,
    max_images: int = 2_000,
    seed: int = 42,
    batch_size: int = 32,
    device: str = "auto",
) -> tuple[dict, list[dict]]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    images = sample_test_products(dataset, category, max_images, seed)
    logger.info("Selected %d held-out %s images", len(images), category)
    embedder = ClipEmbedder(device)
    embeddings = embedder.encode([dataset / image.path for image in images], batch_size)
    metrics, failures = evaluate_retrieval(images, embeddings)
    metrics = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": str(embedder.device),
        "split": "Ebay_test.txt",
        "category": category.value,
        "seed": seed,
        "max_images": max_images,
        **metrics,
    }

    if output is None:
        output = DEFAULT_OUTPUT
        if category != ProductCategory.CHAIR:
            output = output.with_name(f"{output.name}-{category.value}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "failures.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
    with (output / "sample.csv").open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=("image_id", "product_id", "path"))
        writer.writeheader()
        writer.writerows(asdict(image) for image in images)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote baseline reports to %s", output)
    return metrics, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--category", type=ProductCategory, choices=list(ProductCategory), default=ProductCategory.CHAIR)
    parser.add_argument("--max-images", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        metrics, _ = run_baseline(**vars(args))
    except (OSError, ImportError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
