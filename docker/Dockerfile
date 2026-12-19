# syntax=docker/dockerfile:1.7
# RecordTime image: CPU (rendering, benchmarks) or CUDA (training).
#
#   docker build -f docker/Dockerfile --build-arg VARIANT=cpu  -t recordtime:cpu  .
#   docker build -f docker/Dockerfile --build-arg VARIANT=cuda -t recordtime:cuda .
#
# The CUDA variant swaps the locked CPU torch wheel for the same version built for
# CUDA (cu132); the wheel ships its CUDA runtime, so the host only needs an NVIDIA
# driver new enough for CUDA 13.2.
# No data, SoundFonts or credentials are baked in: they come from the bucket at runtime.

ARG PYTHON=3.13

FROM ghcr.io/astral-sh/uv:python${PYTHON}-bookworm-slim AS base
ARG VARIANT=cpu
ARG TORCH_VERSION=2.16.0
ARG CUDA_INDEX=https://download.pytorch.org/whl/cu132
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_LOCKED=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/app/.venv/bin:$PATH

RUN apt-get update -q \
 && apt-get install -y -q --no-install-recommends libfluidsynth3 libsndfile1 ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# dependencies first, for layer caching
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --extra render --extra transcribe --extra track --no-dev --no-install-project
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$VARIANT" = "cuda" ]; then \
      uv pip install --python /app/.venv/bin/python --reinstall-package torch \
        "torch==${TORCH_VERSION}" --index-url "${CUDA_INDEX}"; \
    fi

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY splits ./splits
COPY docker/entrypoint.sh /usr/local/bin/recordtime-entrypoint
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /app/.venv/bin/python --no-deps . \
 && chmod +x /usr/local/bin/recordtime-entrypoint

ENV RECORDTIME_VARIANT=${VARIANT}
ENTRYPOINT ["recordtime-entrypoint"]
CMD ["recordtime", "--help"]
