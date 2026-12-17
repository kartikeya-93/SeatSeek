"""Store catalogue embeddings and query exact cosine neighbours."""

from collections.abc import Iterable

import numpy as np
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row


def upsert_items(conn: Connection, rows: Iterable[tuple[int, str, np.ndarray]]) -> None:
    register_vector(conn)
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO items (product_id, image_path, embedding)
            VALUES (%s, %s, %s)
            ON CONFLICT (image_path) DO UPDATE
            SET product_id = EXCLUDED.product_id,
                embedding = EXCLUDED.embedding
            """,
            rows,
        )


def find_neighbours(conn: Connection, embedding: np.ndarray, limit: int = 12) -> list[dict]:
    if limit < 1:
        raise ValueError("Result limit must be positive.")
    if embedding.ndim != 1 or not np.isclose(np.linalg.norm(embedding), 1, atol=1e-5):
        raise ValueError("The query embedding must be a finite unit vector.")

    register_vector(conn)
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """
            SELECT id, product_id, image_path, embedding <=> %s AS distance
            FROM items
            ORDER BY distance, id
            LIMIT %s
            """,
            (embedding, limit),
        )
        matches = cursor.fetchall()

    for match in matches:
        match["similarity"] = 1 - match.pop("distance")
    return matches
