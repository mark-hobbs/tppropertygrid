# syntax=docker/dockerfile:1
# Build from the repository root for the compute node's architecture:
# docker buildx build --platform linux/arm64 -f cluster/Dockerfile -t REGISTRY/IMAGE:TAG --push .
ARG UV_IMAGE=ghcr.io/astral-sh/uv:python3.12-bookworm-slim
FROM ${UV_IMAGE}
ENV UV_PROJECT_ENVIRONMENT=/opt/tpp-venv \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /deps
COPY pyproject.toml uv.lock ./
# CUDA 12 compiler/runtime libraries come from the locked cuda extra. The host
# provides the NVIDIA driver through Pyxis/Enroot; no GPU is needed at build time.
RUN uv sync --locked --python python3.12 --extra cuda --extra test --no-install-project \
    && sha256sum pyproject.toml uv.lock > /opt/tpp-dependencies.sha256
# The launcher mounts the current source and fixtures at /work, so rebuilding
# this dependency image is only necessary when pyproject.toml or uv.lock changes.
WORKDIR /work
CMD ["bash"]
