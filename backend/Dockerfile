FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
COPY ml/requirements-runtime.txt ml/requirements-runtime.txt
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3' \
    && python -m pip install --no-cache-dir -r backend/requirements.txt

RUN useradd --create-home --uid 10001 --user-group seatseek \
    && install -d -o seatseek -g seatseek /model-cache
COPY backend backend
COPY db/*.py db/
COPY ml/*.py ml/

USER seatseek
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--root-path", "/api"]
