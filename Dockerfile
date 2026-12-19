# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.12-slim-trixie AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first: they change rarely, so this layer is usually reused.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
COPY cotbridge cotbridge
# Reinstall, because uv would otherwise reuse a cached build of this package after a code change.
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-editable --reinstall-package cot-bridge

# Runs the test suite on the target architecture. Not part of the published image.
FROM build AS test
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --extra dev
COPY config.example.yaml ./
COPY data data
COPY scripts scripts
COPY tests tests
COPY netem netem
ENTRYPOINT [".venv/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

FROM python:3.12-slim-trixie
WORKDIR /app
# A new volume mounted here takes over this ownership, so the unprivileged user can write to it.
RUN install -d -o 10001 -g 10001 /assets
COPY --from=build /app/.venv .venv
COPY config.example.yaml ./
COPY data data
COPY scripts/fetch_assets.py scripts/
# The model and the videos are not in the image: they are large, and the model has its own licence.
# These links lead to where they are downloaded.
RUN ln -s /assets/models models \
    && for gpx in data/*.gpx; do ln -s "/assets/${gpx%.gpx}.hevc" data/; done
ENV PATH=/app/.venv/bin:$PATH \
    COTBRIDGE_WEB__HOST=0.0.0.0
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["python", "-m", "cotbridge"]
CMD ["--config", "config.example.yaml"]
