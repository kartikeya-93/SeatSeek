"""Store catalogue embeddings and query exact cosine neighbours."""

from collections.abc import Iterable

import numpy as np
from pgvector.psycopg import register_vector
from psycopg import Connection, sql
from psycopg.rows import dict_row

from ml.product_categories import ProductCategory


def ensure_catalogue_columns(conn: Connection) -> None:
    """Add metadata columns to catalogs created by older versions."""
    columns = conn.execute(
        """
        SELECT attname FROM pg_attribute
        WHERE attrelid = 'items'::regclass AND attname IN ('category', 'title') AND NOT attisdropped
        """,
    ).fetchall()
    if ("category",) not in columns:
        conn.execute("ALTER TABLE items ADD COLUMN IF NOT EXISTS category TEXT NOT NULL DEFAULT 'chair'")
    if ("title",) not in columns:
        conn.execute("ALTER TABLE items ADD COLUMN IF NOT EXISTS title TEXT CHECK (length(title) BETWEEN 1 AND 120)")


def upsert_items(
    conn: Connection, rows: Iterable[tuple[int, str, str | None, np.ndarray]], *, category: ProductCategory = ProductCategory.CHAIR,
) -> None:
    register_vector(conn)
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO items (product_id, image_path, title, embedding, category)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (image_path) DO UPDATE
            SET product_id = EXCLUDED.product_id,
                title = EXCLUDED.title,
                embedding = EXCLUDED.embedding,
                category = EXCLUDED.category
            """,
            ((product_id, image_path, title, embedding, category.value) for product_id, image_path, title, embedding in rows),
        )


def find_neighbours(
    conn: Connection, embedding: np.ndarray, limit: int = 12, *, category: ProductCategory | None = None,
    include_embedding: bool = False,
) -> list[dict]:
    if limit < 1:
        raise ValueError("Result limit must be positive.")
    if embedding.ndim != 1 or not np.isclose(np.linalg.norm(embedding), 1, atol=1e-5):
        raise ValueError("The query embedding must be a finite unit vector.")

    register_vector(conn)
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            sql.SQL("""
            SELECT id, product_id, image_path, title, embedding <=> %s AS distance{embedding_column}
            FROM items
            WHERE category = COALESCE(%s, category)
            ORDER BY distance, id
            LIMIT %s
            """).format(embedding_column=sql.SQL(", embedding::real[] AS embedding" if include_embedding else "")),
            (embedding, category.value if category is not None else None, limit),
        )
        matches = cursor.fetchall()

    for match in matches:
        match["similarity"] = 1 - match.pop("distance")
        if match["title"] is None:
            del match["title"]
    return matches
