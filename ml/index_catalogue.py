"""Index catalogue images or search the catalogue with a photo."""

import argparse
import csv
import json
import logging
import os
from pathlib import Path

import psycopg

from db.catalogue import find_neighbours, upsert_items
from ml.clip_embedder import ClipEmbedder
from ml.evaluate import DEFAULT_DATASET, DEFAULT_OUTPUT


def read_manifest(manifest: Path, dataset: Path) -> list[tuple[int, str]]:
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

            key = path.as_posix()
            if key in entries:
                raise ValueError(f"Duplicate image path at {manifest}:{reader.line_num}: {key}")
            entries[key] = int(product)

    if not entries:
        raise ValueError(f"No catalogue images found in {manifest}.")
    return [(product_id, path) for path, product_id in sorted(entries.items())]


def index_catalogue(
    dsn: str, manifest: Path, dataset: Path, batch_size: int, device: str,
) -> int:
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    entries = read_manifest(manifest, dataset)
    with psycopg.connect(dsn) as conn:
        vectors = ClipEmbedder(device).encode([dataset / path for _, path in entries], batch_size)
        rows = (
            (product_id, path, vector)
            for (product_id, path), vector in zip(entries, vectors, strict=True)
        )
        upsert_items(conn, rows)
    return len(entries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    index = subcommands.add_parser("index", help="Embed and upsert the images in a CSV manifest.")
    index.add_argument("--manifest", type=Path, default=DEFAULT_OUTPUT / "sample.csv")
    index.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    index.add_argument("--batch-size", type=int, default=32)

    search = subcommands.add_parser("search", help="Print the closest catalogue photos as JSON.")
    search.add_argument("image", type=Path)
    search.add_argument("--limit", type=int, default=12)

    for command in (index, search):
        command.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")

    args = parser.parse_args()
    dsn = os.environ.get("SEATSEEK_DATABASE_URL")
    if not dsn:
        parser.error("Set SEATSEEK_DATABASE_URL to your PostgreSQL connection URL.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        if args.command == "index":
            count = index_catalogue(dsn, args.manifest, args.dataset, args.batch_size, args.device)
            print(f"Indexed {count:,} catalogue images.")
        else:
            if not args.image.is_file():
                raise FileNotFoundError(f"Missing query image: {args.image}")
            if args.limit < 1:
                raise ValueError("Result limit must be positive.")
            with psycopg.connect(dsn) as conn:
                embedding = ClipEmbedder(args.device).encode([args.image])[0]
                print(json.dumps(find_neighbours(conn, embedding, args.limit), indent=2))
    except (OSError, ImportError, ValueError, psycopg.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
