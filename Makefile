.PHONY: install run test clean clean-all

install:
	uv sync

run:
	open index.html compute.html

test:
	uv run pytest -q

clean:
	rm -rf .pytest_cache tests/__pycache__ .venv

clean-all: clean
