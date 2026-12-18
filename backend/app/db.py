"""Open a database transaction for an API operation."""

from collections.abc import Iterator
from contextlib import contextmanager
import logging

from fastapi import HTTPException, Request
import psycopg


logger = logging.getLogger(__name__)


@contextmanager
def database(request: Request) -> Iterator[psycopg.Connection]:
    try:
        with psycopg.connect(request.app.state.database_url, connect_timeout=3) as connection:
            yield connection
    except psycopg.OperationalError as error:
        logger.warning("Database operation failed (%s)", type(error).__name__)
        raise HTTPException(status_code=503, detail="Catalogue database unavailable.") from error
