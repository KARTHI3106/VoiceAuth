# =============================================================================
# VoiceAuth API - Makefile
# =============================================================================
# Common commands for development and deployment

.PHONY: help install install-dev run dev test lint format clean docker-build docker-up docker-down

# Default target
help:
	@echo "VoiceAuth API - Available Commands"
	@echo "=================================="
	@echo ""
	@echo "Development:"
	@echo "  make install      Install production dependencies"
	@echo "  make install-dev  Install development dependencies"
	@echo "  make run          Run the API server"
	@echo "  make dev          Run with auto-reload"
	@echo ""
	@echo "Testing & Quality:"
	@echo "  make test         Run tests with coverage"
	@echo "  make lint         Run linters (ruff, mypy)"
	@echo "  make format       Format code with black"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build Build Docker image"
	@echo "  make docker-up    Start containers"
	@echo "  make docker-down  Stop containers"
	@echo ""
	@echo "Utilities:"
	@echo "  make api-key      Generate a new API key"
	@echo "  make download     Download ML model"
	@echo "  make clean        Clean up cache files"

# -----------------------------------------------------------------------------
# Development
# -----------------------------------------------------------------------------

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt
	pre-commit install

run:
	uvicorn app.main:app --host 0.0.0.0 --port 8000

dev:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# -----------------------------------------------------------------------------
# Testing & Quality
# -----------------------------------------------------------------------------

test:
	pytest tests/ -v --cov=app --cov-report=term-missing

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

lint:
	ruff check app/ tests/
	mypy app/

format:
	black app/ tests/
	ruff check --fix app/ tests/

# -----------------------------------------------------------------------------
# Docker
# -----------------------------------------------------------------------------

docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f api

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

api-key:
	python scripts/generate_api_key.py

download:
	python scripts/download_model.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name ".coverage" -delete 2>/dev/null || true
