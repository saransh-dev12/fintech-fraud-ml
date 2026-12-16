FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRAUD_MODEL_PATH=/app/models/model.joblib

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --default-timeout=300 --retries 5 \
    --extra-index-url https://download.pytorch.org/whl/cpu .

COPY configs ./configs
# The model bundle is produced by `make train` before building the image.
COPY models ./models

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "fraud_ml.api:app", "--host", "0.0.0.0", "--port", "8000"]
