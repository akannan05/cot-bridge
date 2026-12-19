.PHONY: install assets lint test run

install:  ## Create .venv and install the package with dev tools, at locked versions
	uv sync --extra dev

assets:  ## Download the detection model and sample video
	uv run python scripts/fetch_assets.py

lint:
	uv run --extra dev ruff check .
	uv run --extra dev ruff format --check .
	uv run --extra dev mypy --strict cotbridge

test:
	uv run --extra dev pytest -q

run: assets
	uv run python -m cotbridge --config config.example.yaml
