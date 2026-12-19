"""Request and response shapes for the SeatSeek API."""

from typing import Annotated

from pydantic import BaseModel, Field, StrictBool


MAX_ITEM_ID = 2**31 - 1


class SearchMatch(BaseModel):
    id: int
    product_id: int
    image_url: str
    similarity: float
    title: str | None = None
    style_reasons: list[str] = Field(default_factory=list)


class ShoppingSearch(BaseModel):
    matches: list[SearchMatch]
    shopping_query: str | None
    style_ranked: bool = False


class FeedbackIn(BaseModel):
    item_id: Annotated[int, Field(strict=True, ge=1, le=MAX_ITEM_ID)]
    is_good: StrictBool


class FeedbackReceipt(FeedbackIn):
    id: int
