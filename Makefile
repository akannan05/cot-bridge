.PHONY: install lint test run

install:  ## Create .venv and install the package with dev tools, at locked versions
	uv sync --extra dev

lint:
	uv run --extra dev ruff check .
	uv run --extra dev ruff format --check .
	uv run --extra dev mypy --strict cotbridge

test:
	uv run --extra dev pytest -q

run:
	uv run python -m cotbridge --config config.example.yaml
