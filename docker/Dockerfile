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
    pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -e ".[text,dev,dashboard,notebook]"

EXPOSE 8501

CMD ["arena", "--help"]
