.PHONY: install assets lint test run build-multiarch linktest benchmark evaluate-cutoff

install:  ## Create .venv and install the package with dev tools, at locked versions
	uv sync --extra dev

DRIVE ?= sf_drive

assets:  ## Download the detection model and a drive's video. DRIVE=all downloads every video.
	uv run python scripts/fetch_assets.py --drive $(DRIVE)

lint:
	uv run --extra dev ruff check .
	uv run --extra dev ruff format --check .
	uv run --extra dev mypy --strict cotbridge netem

test:
	uv run --extra dev pytest -q

run: assets  ## Run the bridge. DRIVE is one of the names in data/drives.toml.
	COTBRIDGE_DRIVE=$(DRIVE) uv run python -m cotbridge --config config.example.yaml

build-multiarch:  ## Build for both architectures. The result stays in the build cache.
	docker buildx inspect cot-bridge >/dev/null 2>&1 || docker buildx create --name cot-bridge
	docker buildx build --builder cot-bridge --platform linux/amd64,linux/arm64 -t cot-bridge .

PROFILE ?= good

linktest:  ## Measure delivery over an emulated link for 5 minutes. PROFILE is good, degraded or bad.
	DRIVE=$(DRIVE) uv run python -m netem.linktest --profile $(PROFILE)

benchmark:  ## Measure how fast the bridge runs on this machine, inside the Docker image.
	docker compose build -q bridge
	docker compose run --rm -v ./scripts/benchmark.py:/app/scripts/benchmark.py:ro \
		--entrypoint python bridge scripts/benchmark.py

evaluate-cutoff:  ## Measure how well objects cut off by the side of the picture are placed.
	uv run python scripts/fetch_assets.py --drive all
	uv run python scripts/evaluate_cutoff.py --output results/cutoff.json
