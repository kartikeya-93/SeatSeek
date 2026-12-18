"""Build a reproducible chair sample from the Stanford Online Products split."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from random import Random


@dataclass(frozen=True)
class ChairImage:
    image_id: int
    product_id: int
    path: str


def read_chair_index(index_path: Path) -> list[ChairImage]:
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing {index_path}. Extract the Stanford Online Products archive first.")

    chairs = []
    image_ids = set()
    paths = set()
    with index_path.open(encoding="utf-8-sig") as index:
        if index.readline().split() != ["image_id", "class_id", "super_class_id", "path"]:
            raise ValueError(f"Unexpected metadata header in {index_path}")

        for line_number, line in enumerate(index, start=2):
            fields = line.strip().split(maxsplit=3)
            if not fields:
                continue
            if len(fields) != 4:
                raise ValueError(f"Invalid metadata at {index_path}:{line_number}")

            path = PurePosixPath(fields[3])
            if not path.parts or path.parts[0] != "chair_final":
                continue
            if len(path.parts) != 2 or path.suffix.lower() not in {".jpg", ".jpeg"}:
                raise ValueError(f"Invalid chair image path at {index_path}:{line_number}")

            image_id, product_id = map(int, fields[:2])
            path_string = path.as_posix()
            if image_id in image_ids or path_string in paths:
                raise ValueError(f"Duplicate chair image at {index_path}:{line_number}")
            image_ids.add(image_id)
            paths.add(path_string)
            chairs.append(ChairImage(image_id, product_id, path_string))

    if not chairs:
        raise ValueError(f"No chair images found in {index_path}")
    return chairs


def sample_test_chairs(root: Path, max_images: int = 2_000, seed: int = 42) -> list[ChairImage]:
    if max_images < 4:
        raise ValueError("Max images must be at least four to include two products with matches.")

    train = read_chair_index(root / "Ebay_train.txt")
    test = read_chair_index(root / "Ebay_test.txt")
    if {image.product_id for image in train} & {image.product_id for image in test}:
        raise ValueError("The training and test indexes share chair product IDs.")

    return sample_chair_products(root, test, max_images, seed)


def split_training_chairs(
    root: Path, seed: int, max_train_images: int | None, max_validation_images: int | None,
) -> tuple[list[ChairImage], list[ChairImage]]:
    """Split the official training images into product-disjoint fit and validation sets."""
    images = read_chair_index(root / "Ebay_train.txt")
    counts = Counter(image.product_id for image in images)
    product_ids = sorted(product_id for product_id, count in counts.items() if count >= 2)
    if len(product_ids) < 4:
        raise ValueError("Training and validation require at least four products with multiple views.")
    Random(seed).shuffle(product_ids)
    validation_count = min(len(product_ids) - 2, max(2, round(len(product_ids) * 0.15)))
    validation_ids = set(product_ids[:validation_count])
    training = [image for image in images if image.product_id not in validation_ids]
    validation = [image for image in images if image.product_id in validation_ids]
    return (
        sample_chair_products(root, training, max_train_images, seed),
        sample_chair_products(root, validation, max_validation_images, seed),
    )


def sample_chair_products(
    root: Path, images: list[ChairImage], max_images: int | None, seed: int,
) -> list[ChairImage]:
    if max_images is None:
        max_images = len(images)
    if max_images < 4:
        raise ValueError("Max images must be at least four to include two products with matches.")

    groups = defaultdict(list)
    for image in images:
        groups[image.product_id].append(image)

    product_ids = sorted(product_id for product_id, images in groups.items() if len(images) >= 2)
    smallest = sorted(product_ids, key=lambda product_id: len(groups[product_id]))[:2]
    if len(smallest) < 2 or sum(len(groups[product_id]) for product_id in smallest) > max_images:
        raise ValueError("Two complete chair products are required. Check the index or increase the image limit.")
    Random(seed).shuffle(product_ids)

    sample = []
    for product_id in product_ids:
        views = groups[product_id]
        remaining = max_images - len(sample)
        if not sample:
            # Leave room for the smallest other product when taking the first group.
            partner_id = smallest[1] if product_id == smallest[0] else smallest[0]
            remaining -= len(groups[partner_id])
        if len(views) <= remaining:
            sample.extend(views)

    for image in sample:
        if not (root / image.path).is_file():
            raise FileNotFoundError(f"Missing {root / image.path}. Check that chair_final/ is fully extracted.")

    return sorted(sample, key=lambda image: image.image_id)
