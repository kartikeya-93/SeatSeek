"""Compare frozen backbones and train a contrastive chair retrieval projection."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import json
import logging
from math import ceil
from pathlib import Path

import numpy as np

from ml.clip_embedder import MODEL_ID as CLIP_ID, MODEL_REVISION as CLIP_REVISION, ClipEmbedder, resolve_device
from ml.dinov2_embedder import MODEL_ID as DINO_ID, MODEL_REVISION as DINO_REVISION, Dinov2Embedder
from ml.evaluate import DEFAULT_DATASET, RECALL_CUTOFFS, evaluate_retrieval
from ml.prepare_data import ProductImage, sample_test_chairs, split_training_chairs


DEFAULT_OUTPUT = Path("results/metric-learning")
BACKBONES = {
    "clip-vit-b32": (CLIP_ID, CLIP_REVISION, ClipEmbedder),
    "dinov2-small": (DINO_ID, DINO_REVISION, Dinov2Embedder),
}
LEARNING_RATE = 0.0005
TEMPERATURE = 0.10
PRODUCTS_PER_BATCH = 16
VIEWS_PER_PRODUCT = 4
logger = logging.getLogger(__name__)


def recall_key(metrics: dict) -> tuple[float, ...]:
    return tuple(metrics[f"recall@{cutoff}"] for cutoff in RECALL_CUTOFFS)


def project_embeddings(embeddings: np.ndarray, weight: np.ndarray) -> np.ndarray:
    projected = embeddings @ weight.T
    return projected / np.linalg.norm(projected, axis=1, keepdims=True)


def fit_projection(
    training: list[ProductImage], train_vectors: np.ndarray,
    validation: list[ProductImage], validation_vectors: np.ndarray, epochs: int, seed: int,
) -> tuple[np.ndarray, list[dict], int]:
    import torch
    from torch.nn import functional as F

    features = torch.from_numpy(train_vectors)
    labels = torch.tensor([image.product_id for image in training])
    groups = defaultdict(list)
    for index, image in enumerate(training):
        groups[image.product_id].append(index)

    dimensions = train_vectors.shape[1]
    projection = torch.nn.Linear(dimensions, dimensions, bias=False)
    torch.nn.init.eye_(projection.weight)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(seed)
    product_ids = sorted(groups)
    batch_count = ceil(len(product_ids) / PRODUCTS_PER_BATCH)
    history = []
    best_weight = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        losses = []
        batches = np.array_split(rng.permutation(product_ids), batch_count)
        for products in batches:
            indices = np.concatenate([
                rng.choice(groups[product], min(len(groups[product]), VIEWS_PER_PRODUCT), replace=False)
                for product in products
            ])
            batch_labels = labels[indices]
            diagonal = torch.eye(len(indices), dtype=torch.bool)
            positives = (batch_labels[:, None] == batch_labels[None, :]) & ~diagonal
            vectors = F.normalize(projection(features[indices]), dim=1)
            logits = (vectors @ vectors.T / TEMPERATURE).masked_fill(diagonal, -torch.inf)
            log_probabilities = logits - logits.logsumexp(dim=1, keepdim=True)
            positive_log_probabilities = log_probabilities.masked_fill(~positives, 0).sum(dim=1)
            loss = -(positive_log_probabilities / positives.sum(dim=1)).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        weight = projection.weight.detach().numpy()
        metrics, _ = evaluate_retrieval(validation, project_embeddings(validation_vectors, weight))
        if best_weight is None or recall_key(metrics) > recall_key(history[best_epoch - 1]["validation"]):
            best_weight = weight.copy()
            best_epoch = epoch
        history.append({"epoch": epoch, "mean_loss": float(np.mean(losses)), "validation": metrics})
        logger.info("Epoch %d/%d, validation Recall@1 %.2f%%", epoch, epochs, metrics["recall@1"] * 100)

    return best_weight, history, best_epoch


def run_experiment(
    dataset: Path, output: Path, *, seed: int, batch_size: int, device: str, epochs: int,
    max_test_images: int, max_train_images: int | None, max_validation_images: int | None,
) -> dict:
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epoch count and batch size must be positive.")

    training, validation = split_training_chairs(dataset, seed, max_train_images, max_validation_images)
    test = sample_test_chairs(dataset, max_test_images, seed)
    device = resolve_device(device)
    paths = {
        "train": [dataset / image.path for image in training],
        "validation": [dataset / image.path for image in validation],
        "test": [dataset / image.path for image in test],
    }
    logger.info("Using %d training, %d validation, and %d test images", len(training), len(validation), len(test))

    baselines = {}
    validation_vectors = {}
    for name, (model_id, revision, create_embedder) in BACKBONES.items():
        encoder = create_embedder(device)
        vectors = encoder.encode(paths["validation"], batch_size)
        metrics, _ = evaluate_retrieval(validation, vectors)
        baselines[name] = {"model": model_id, "revision": revision, "dimensions": vectors.shape[1], "validation": metrics}
        validation_vectors[name] = vectors
        del encoder

    selected = max(baselines, key=lambda name: recall_key(baselines[name]["validation"]))
    logger.info("Selected %s on validation Recall@K", selected)
    encoder = BACKBONES[selected][2](device)
    train_vectors = encoder.encode(paths["train"], batch_size)
    weight, history, best_epoch = fit_projection(
        training, train_vectors, validation, validation_vectors[selected], epochs, seed,
    )

    selected_test_vectors = encoder.encode(paths["test"], batch_size)
    del encoder
    baselines[selected]["test"], failures_before = evaluate_retrieval(test, selected_test_vectors)
    projection_test, failures_after = evaluate_retrieval(test, project_embeddings(selected_test_vectors, weight))
    for name, (_, _, create_embedder) in BACKBONES.items():
        if name != selected:
            encoder = create_embedder(device)
            baselines[name]["test"], _ = evaluate_retrieval(test, encoder.encode(paths["test"], batch_size))

    report = {
        "seed": seed,
        "embedding_device": device,
        "training_images": len(training),
        "training_products": len({image.product_id for image in training}),
        "baseline_models": baselines,
        "selected_backbone": selected,
        "selection_order": [f"recall@{cutoff}" for cutoff in RECALL_CUTOFFS],
        "projection": {
            "learning_rate": LEARNING_RATE,
            "temperature": TEMPERATURE,
            "products_per_batch": PRODUCTS_PER_BATCH,
            "max_views_per_product": VIEWS_PER_PRODUCT,
            "selected_epoch": best_epoch,
            "epochs": history,
            "test": projection_test,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "splits.csv").open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=("split", "image_id", "product_id", "path"))
        writer.writeheader()
        for split, images in (("train", training), ("validation", validation), ("test", test)):
            writer.writerows({"split": split, **asdict(image)} for image in images)
    np.savez(output / "projection.npz", weight=weight, backbone=baselines[selected]["model"], revision=baselines[selected]["revision"])
    for filename, payload in (
        ("failures_before.json", failures_before), ("failures_after.json", failures_after), ("report.json", report),
    ):
        (output / filename).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-test-images", type=int, default=2_000)
    parser.add_argument("--max-train-images", type=int)
    parser.add_argument("--max-validation-images", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        report = run_experiment(**vars(args))
    except (OSError, ImportError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    for name, result in report["baseline_models"].items():
        print(f"{name} test Recall@1/5/10: {', '.join(f'{value:.2%}' for value in recall_key(result['test']))}")
    projected_scores = recall_key(report["projection"]["test"])
    print(f"{report['selected_backbone']} with projection: {', '.join(f'{value:.2%}' for value in projected_scores)}")
    print(f"Experiment reports saved to {args.output}")


if __name__ == "__main__":
    main()
