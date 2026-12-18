"""Load the model and publish the SeatSeek API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI
from starlette.requests import Request

from backend.app.db import database
from backend.app.routes import feedback, search
from ml.chair_shopping import ChairShopping
from ml.clip_embedder import ClipEmbedder
from ml.evaluate import DEFAULT_DATASET


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    database_url = os.environ.get("SEATSEEK_DATABASE_URL")
    if not database_url:
        raise RuntimeError("Set SEATSEEK_DATABASE_URL before starting the API.")

    app.state.database_url = database_url
    app.state.dataset_root = Path(os.environ.get("SEATSEEK_DATASET_DIR", DEFAULT_DATASET)).resolve()
    app.state.inference_lock = Lock()
    try:
        app.state.chair_shopping = ChairShopping()
    except OSError as error:
        logger.warning("Chair shopping descriptions unavailable: %s", error)
        app.state.chair_shopping = None
    app.state.embedder = ClipEmbedder(os.environ.get("SEATSEEK_DEVICE", "auto"))
    yield


app = FastAPI(title="SeatSeek", lifespan=lifespan, max_body_size=16 * 1024)
app.include_router(search.router)
app.include_router(feedback.router)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    with database(request) as connection:
        connection.execute("SELECT 1")
    return {"status": "ok"}
