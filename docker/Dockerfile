FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ARENA_DEVICE=cpu

COPY pyproject.toml ./
COPY arena ./arena
COPY configs ./configs
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[dev,dashboard,notebook]"

EXPOSE 8501

CMD ["arena", "--help"]
