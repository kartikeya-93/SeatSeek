"""Record a judgment on a catalogue result."""

from fastapi import APIRouter, HTTPException, Request
from psycopg.errors import ForeignKeyViolation

from backend.app.db import database
from backend.app.schemas import FeedbackIn, FeedbackReceipt


router = APIRouter()


@router.post("/feedback", status_code=201)
def create_feedback(feedback: FeedbackIn, request: Request) -> FeedbackReceipt:
    try:
        with database(request) as connection:
            row = connection.execute(
                "INSERT INTO feedback (item_id, is_good) VALUES (%s, %s) RETURNING id",
                (feedback.item_id, feedback.is_good),
            ).fetchone()
    except ForeignKeyViolation as error:
        raise HTTPException(status_code=404, detail="Catalogue item not found.") from error

    return FeedbackReceipt(id=row[0], item_id=feedback.item_id, is_good=feedback.is_good)
