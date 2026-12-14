# Two entry points: `--target api` (FastAPI wrapper) and `--target ui`
# (UI demo), both share the dependency layer.

ARG PYTHON_IMAGE=python:3.12-slim
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.10.6

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /src
COPY pyproject.toml uv.lock ./
# Dependencies only, so editing source doesn't reinstall them. The cache mount keeps
# wheels out of the layer while still making rebuilds cheap. torch comes from the CPU
# index via pyproject's tool.uv.sources. The av extra (PyAV, Whisper) is what audio and
# video uploads need; without it they fail on import.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --no-editable --extra av \
    && rm -rf /opt/venv/lib/python3.12/site-packages/torch/test \
              /opt/venv/lib/python3.12/site-packages/torch/include

FROM ${PYTHON_IMAGE} AS runtime
# tesseract is the OCR binary, ffmpeg is the scene detector.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr ffmpeg ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root, and a writable HOME: Streamlit and huggingface_hub both want one. The
# cache dir is created here, not left for huggingface_hub to make on first download,
# because a fresh named volume inherits its mount point's ownership from the image at
# attach time — create it root-owned instead and 'rag' can never write into it.
RUN useradd --create-home --uid 10001 rag \
    && mkdir -p /home/rag/.cache/huggingface /home/rag/uploads \
    && chown -R rag:rag /home/rag/.cache /home/rag/uploads
COPY --from=builder --chown=root:root /opt/venv /opt/venv

WORKDIR /app
COPY --chown=rag:rag config.py loaders.py main.py server.py app.py ui_service.py ./
# The template, so the image starts without a mounted config (the demo bundle). It holds
# no secrets, and RAG_STORE_HOST points it at the store; a mounted config.json wins.
COPY --chown=rag:rag config.template.json ./config.json
COPY --chown=rag:rag src ./src

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/rag \
    HF_HOME=/home/rag/.cache/huggingface \
    RAG_CONFIG=/app/config.json \
    RAG_UPLOAD_DIR=/home/rag/uploads \
    RAG_OBSERVABILITY=0

ARG VERSION=dev
LABEL org.opencontainers.image.version=$VERSION

# Model weights are not baked: they are downloaded on first use into HF_HOME, which
# compose keeps on a volume. Mount that volume (or pre-warm it) for an offline host.
USER rag

FROM runtime AS api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS ui
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "app.py"]
