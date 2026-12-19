"""Index catalogue images or search the catalogue with a photo."""

import argparse
from collections import defaultdict
import csv
import json
import logging
import os
from pathlib import Path

import psycopg

from db.catalogue import ensure_catalogue_columns, find_neighbours, upsert_items
from ml.clip_embedder import ClipEmbedder
from ml.evaluate import DEFAULT_DATASET, DEFAULT_OUTPUT
from ml.prepare_data import sample_test_chairs
from ml.product_categories import ProductCategory


def read_manifest(manifest: Path, dataset: Path) -> list[tuple[int, str, ProductCategory, str | None]]:
    dataset = dataset.resolve()
    entries = {}
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"product_id", "path"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{manifest} needs product_id and path columns.")

        for line in reader:
            path = Path(line["path"] or ".")
            source = (dataset / path).resolve()
            if path.is_absolute() or ".." in path.parts or not source.is_relative_to(dataset):
                raise ValueError(f"Use a relative path inside the dataset at {manifest}:{reader.line_num}.")
            if not source.is_file():
                raise FileNotFoundError(f"Missing catalogue image: {source}")

            product = (line["product_id"] or "").strip()
            if not product.isascii() or not product.isdecimal() or not 0 < int(product) < 2**31:
                raise ValueError(f"Expected a positive PostgreSQL integer at {manifest}:{reader.line_num}.")

            category_name = (line.get("category") or "").strip() or ProductCategory.CHAIR
            try:
                category = ProductCategory(category_name)
            except ValueError as error:
                raise ValueError(f"Unsupported category {category_name!r} at {manifest}:{reader.line_num}.") from error

            title = (line.get("title") or "").strip()
            if len(title) > 120:
                raise ValueError(f"Expected at most 120 characters for title at {manifest}:{reader.line_num}.")

            key = path.as_posix()
            if key in entries:
                raise ValueError(f"Duplicate image path at {manifest}:{reader.line_num}: {key}")
            entries[key] = (int(product), category, title or None)

    if not entries:
        raise ValueError(f"No catalogue images found in {manifest}.")
    return [(product_id, path, category, title) for path, (product_id, category, title) in sorted(entries.items())]


def index_catalogue(
    dsn: str, manifest: Path, dataset: Path, batch_size: int, device: str,
    *, stanford_test_sample: int | None = None,
) -> int:
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if stanford_test_sample is None:
        entries = read_manifest(manifest, dataset)
    else:
        images = sample_test_chairs(dataset, max_images=stanford_test_sample)
        entries = [(image.product_id, image.path, ProductCategory.CHAIR, None) for image in sorted(images, key=lambda image: image.path)]

    vectors = ClipEmbedder(device).encode([dataset / path for _, path, _, _ in entries], batch_size)
    rows_by_category = defaultdict(list)
    for (product_id, path, category, title), vector in zip(entries, vectors, strict=True):
        rows_by_category[category].append((product_id, path, title, vector))

    with psycopg.connect(dsn) as conn:
        ensure_catalogue_columns(conn)
        for category, rows in rows_by_category.items():
            upsert_items(conn, rows, category=category)
    return len(entries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    index = subcommands.add_parser("index", help="Embed and upsert catalogue images.")
    sources = index.add_mutually_exclusive_group()
    sources.add_argument("--manifest", type=Path, default=DEFAULT_OUTPUT / "sample.csv")
    sources.add_argument("--stanford-test-sample", type=int, metavar="MAX_IMAGES", help="Select whole products from the official test split using seed 42.")
    index.add_argument("--dataset", type=Path, default=Path(os.environ.get("SEATSEEK_DATASET_DIR", DEFAULT_DATASET)))
    index.add_argument("--batch-size", type=int, default=32)

    search = subcommands.add_parser("search", help="Print the closest catalogue photos as JSON.")
    search.add_argument("image", type=Path)
    search.add_argument("--limit", type=int, default=12)
    search.add_argument("--category", type=ProductCategory, choices=list(ProductCategory))

    for command in (index, search):
        command.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")

    args = parser.parse_args()
    dsn = os.environ.get("SEATSEEK_DATABASE_URL")
    if not dsn:
        parser.error("Set SEATSEEK_DATABASE_URL to your PostgreSQL connection URL.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        if args.command == "index":
            count = index_catalogue(
                dsn, args.manifest, args.dataset, args.batch_size, args.device,
                stanford_test_sample=args.stanford_test_sample,
            )
            print(f"Indexed {count:,} catalogue images.")
        else:
            if not args.image.is_file():
                raise FileNotFoundError(f"Missing query image: {args.image}")
            if args.limit < 1:
                raise ValueError("Result limit must be positive.")
            embedding = ClipEmbedder(args.device).encode([args.image])[0]
            with psycopg.connect(dsn) as conn:
                ensure_catalogue_columns(conn)
                print(json.dumps(find_neighbours(conn, embedding, args.limit, category=args.category), indent=2))
    except (OSError, ImportError, ValueError, psycopg.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
