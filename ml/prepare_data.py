"""Build reproducible product samples from the Stanford Online Products split."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from random import Random

from ml.product_categories import ProductCategory


@dataclass(frozen=True)
class ProductImage:
    image_id: int
    product_id: int
    path: str


def read_product_index(index_path: Path, category: ProductCategory) -> list[ProductImage]:
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing {index_path}. Extract the Stanford Online Products archive first.")

    images = []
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
            if not path.parts or path.parts[0] != f"{category.value}_final":
                continue
            if len(path.parts) != 2 or path.suffix.lower() not in {".jpg", ".jpeg"}:
                raise ValueError(f"Invalid {category} image path at {index_path}:{line_number}")

            image_id, product_id = map(int, fields[:2])
            path_string = path.as_posix()
            if image_id in image_ids or path_string in paths:
                raise ValueError(f"Duplicate {category} image at {index_path}:{line_number}")
            image_ids.add(image_id)
            paths.add(path_string)
            images.append(ProductImage(image_id, product_id, path_string))

    if not images:
        raise ValueError(f"No {category} images found in {index_path}")
    return images


def read_chair_index(index_path: Path) -> list[ProductImage]:
    return read_product_index(index_path, ProductCategory.CHAIR)


def sample_test_products(
    root: Path, category: ProductCategory, max_images: int = 2_000, seed: int = 42,
) -> list[ProductImage]:
    if max_images < 4:
        raise ValueError("Max images must be at least four to include two products with matches.")

    train = read_product_index(root / "Ebay_train.txt", category)
    test = read_product_index(root / "Ebay_test.txt", category)
    if {image.product_id for image in train} & {image.product_id for image in test}:
        raise ValueError(f"The training and test indexes share {category} product IDs.")

    sample = sample_products(test, max_images, seed)
    validate_images(root, sample)
    return sample


def sample_test_chairs(root: Path, max_images: int = 2_000, seed: int = 42) -> list[ProductImage]:
    return sample_test_products(root, ProductCategory.CHAIR, max_images, seed)


def split_training_chairs(
    root: Path, seed: int, max_train_images: int | None, max_validation_images: int | None,
) -> tuple[list[ProductImage], list[ProductImage]]:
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
    training_sample = sample_products(training, max_train_images, seed)
    validation_sample = sample_products(validation, max_validation_images, seed)
    validate_images(root, training_sample)
    validate_images(root, validation_sample)
    return training_sample, validation_sample


def sample_products(images: list[ProductImage], max_images: int | None, seed: int) -> list[ProductImage]:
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
        raise ValueError("Two complete products are required. Check the index or increase the image limit.")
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

    return sorted(sample, key=lambda image: image.image_id)


def validate_images(root: Path, images: list[ProductImage]) -> None:
    for image in images:
        if not (root / image.path).is_file():
            raise FileNotFoundError(f"Missing {root / image.path}. Extract the dataset images for this category.")
