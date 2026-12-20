# ARENA artifact image (CPU). Build from the repository root:
#   docker build -f docker/Dockerfile -t arena .
# Reproduce the fast-mode paper tables (outputs land in the mounted folder):
#   docker run --rm -v "$PWD/outputs:/app/outputs" arena reproduce --paper --fast --resume
# Rebuild figures/tables and check determinism:
#   docker run --rm -v "$PWD/outputs:/app/outputs" arena paper-assets --run outputs/paper_v2/fast --skip-arena-runs
#   docker run --rm --entrypoint python arena scripts/check_reproducible.py --out outputs/repro_check
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ARENA_DEVICE=cpu \
    PYTHONHASHSEED=0

# git: the robustbench extra installs from GitHub.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml constraints.txt ./
COPY arena ./arena
COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests
COPY notebooks ./notebooks
COPY paper ./paper

# CPU torch first, then ARENA with every research extra under the shared pins (never upgrades the core).
RUN pip install --no-cache-dir --upgrade "pip<25" && \
    pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -e ".[text,dev,dashboard,notebook,robustbench,textattack]" -c constraints.txt

EXPOSE 8501

ENTRYPOINT ["arena"]
CMD ["--help"]
