.PHONY: setup lint format typecheck test check demo results report

UV ?= uv
PY ?= $(UV) run python
QUEUE := ../build-queue/heavy.py
ENV_THREADS := OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4

setup:
	$(UV) sync --dev

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

typecheck:
	$(UV) run mypy --strict src/

test:
	$(ENV_THREADS) $(UV) run pytest

check: lint typecheck test

demo:
	$(ENV_THREADS) $(UV) run llm-spec demo

results:
	@if [ -f "$(QUEUE)" ]; then \
		$(ENV_THREADS) python3 "$(QUEUE)" --name llm-speculative-decoding --max-minutes 8 -- $(UV) run llm-spec results; \
	else \
		$(ENV_THREADS) $(UV) run llm-spec results; \
	fi

report:
	$(UV) run llm-spec report
