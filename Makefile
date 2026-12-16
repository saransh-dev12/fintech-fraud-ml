PYTHON ?= python3.11
VENV := .venv
BIN := $(VENV)/bin
CONFIG ?= configs/default.yaml
SEED ?= 42

.PHONY: setup data eda train test lint run docker-build clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install --default-timeout=120 --retries 5 \
		--extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

data:
	$(BIN)/python -m fraud_ml.cli data --config $(CONFIG)

eda:
	$(BIN)/python -m fraud_ml.cli eda --config $(CONFIG)

train:
	$(BIN)/python -m fraud_ml.cli train --config $(CONFIG) --seed $(SEED)

test:
	$(BIN)/pytest

lint:
	$(BIN)/ruff check .

run:
	$(BIN)/uvicorn fraud_ml.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t fintech-fraud-ml:latest .

clean:
	rm -rf .pytest_cache .ruff_cache
