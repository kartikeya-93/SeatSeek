"""Search an uploaded photo and serve matched catalogue images."""

from typing import Annotated

import numpy as np
from fastapi import APIRouter, File, HTTPException, Path, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from backend.app.db import database
from backend.app.schemas import MAX_ITEM_ID, SearchMatch, ShoppingSearch
from db.catalogue import find_neighbours
from ml.clip_embedder import prepare_rgb_image
from ml.product_categories import ProductCategory
from ml.style_ranking import StyleRanker


router = APIRouter()
MAX_UPLOAD_BYTES = 10 * 1024**2
MAX_IMAGE_PIXELS = 24_000_000
RESULT_LIMIT = 12
STYLE_CANDIDATE_LIMIT = 36
QUERY_FORMATS = ("JPEG", "PNG", "WEBP")
CATALOGUE_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


@router.post("/search", max_body_size=MAX_UPLOAD_BYTES + 64 * 1024, response_model_exclude_unset=True)
def search(
    request: Request, file: Annotated[UploadFile, File()], category: ProductCategory = ProductCategory.CHAIR,
) -> list[SearchMatch]:
    return find_matches(request, encode_upload(request, file), category)


@router.post("/search/with-shopping", max_body_size=MAX_UPLOAD_BYTES + 64 * 1024, response_model_exclude_unset=True)
def search_with_shopping(
    request: Request, file: Annotated[UploadFile, File()], category: ProductCategory = ProductCategory.CHAIR,
    style_reference: bool = False,
) -> ShoppingSearch:
    embedding = encode_upload(request, file)
    shopping = request.app.state.product_shopping
    ranker = shopping.style_ranker if style_reference and shopping is not None else None
    response = ShoppingSearch(
        matches=find_matches(request, embedding, category, ranker=ranker),
        shopping_query=shopping.phrase(embedding, category) if shopping is not None else None,
    )
    if ranker is not None:
        response.style_ranked = True
    return response


def encode_upload(request: Request, file: UploadFile) -> np.ndarray:
    if file.size == 0:
        raise HTTPException(status_code=400, detail="Upload a nonempty image.")
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The image exceeds 10 MiB.")

    with request.app.state.inference_lock:
        try:
            with Image.open(file.file, formats=QUERY_FORMATS) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="The image exceeds 24 megapixels.")
                rgb = prepare_rgb_image(image)
        except Image.DecompressionBombError as error:
            raise HTTPException(status_code=413, detail="The image exceeds 24 megapixels.") from error
        except (OSError, SyntaxError, ValueError) as error:
            raise HTTPException(status_code=415, detail="Upload a valid JPEG, PNG, or WebP image.") from error

        return request.app.state.embedder.encode_rgb_images([rgb])[0]


def find_matches(
    request: Request, embedding: np.ndarray, category: ProductCategory, *, ranker: StyleRanker | None = None,
) -> list[SearchMatch]:
    with database(request) as connection:
        matches = find_neighbours(
            connection, embedding, STYLE_CANDIDATE_LIMIT if ranker is not None else RESULT_LIMIT,
            category=category, include_embedding=ranker is not None,
        )

    if ranker is not None:
        matches = ranker.rank(embedding, matches, category=category)[:RESULT_LIMIT]

    return [
        SearchMatch(
            image_url=request.url_for("catalogue_image", item_id=match["id"]).path,
            **match,
        )
        for match in matches
    ]


@router.get("/items/{item_id}/image", response_class=FileResponse)
def catalogue_image(request: Request, item_id: Annotated[int, Path(ge=1, le=MAX_ITEM_ID)]) -> FileResponse:
    with database(request) as connection:
        row = connection.execute("SELECT image_path FROM items WHERE id = %s", (item_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Catalogue image not found.")

    root = request.app.state.dataset_root
    image_path = (root / row[0]).resolve()
    media_type = CATALOGUE_MEDIA_TYPES.get(image_path.suffix.lower())
    if not image_path.is_relative_to(root) or media_type is None or not image_path.is_file():
        raise HTTPException(status_code=404, detail="Catalogue image not found.")

    return FileResponse(image_path, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})
