VENV := .venv/bin
PKG_TESTS := $(wildcard test_*.py)

.PHONY: test cover lint fmt check

test:
	$(VENV)/python -m pytest -q

cover:
	$(VENV)/python -m pytest -q --cov=. --cov-report=term-missing \
		--cov-config=.coveragerc

lint:
	$(VENV)/black --check .
	$(VENV)/bandit -q -r . -x ./.venv,./__pycache__ --skip B101

fmt:
	$(VENV)/black .

check: fmt test cover lint
