# ============================================================
# TurboQuant Test Runner
# ============================================================
# Tiers:
#   make test-unit        Pure math/logic, CPU only, ~60 seconds
#   make test-smoke       Server endpoints, CPU + small model, ~10 min
#   make test-gpu         Full GPU e2e with 8B model
#   make test-gpu-70b     Full GPU e2e with 70B model (release gate)
#   make test-all         unit + smoke (no GPU required)
#   make test-release     All three tiers (full release gate)
# ============================================================

PYTHON      ?= python
PYTEST      ?= pytest
SERVER_URL  ?= http://localhost:8000
SMALL_MODEL ?= meta-llama/Llama-3.1-8B-Instruct
LARGE_MODEL ?= meta-llama/Llama-3.1-70B-Instruct
PORT        ?= 8000

.PHONY: install install-dev test-unit test-smoke test-gpu test-gpu-70b \
        test-all test-release server-small lint clean help

# ── Dependencies ──────────────────────────────────────────────────────────────

install:
	pip install -r requirements.txt

install-dev: install
	pip install pytest pytest-asyncio httpx

# ── Unit tests (no model, no GPU) ────────────────────────────────────────────

test-unit:
	@echo "╔══════════════════════════════════════════════╗"
	@echo "║  Layer 1: Unit tests (CPU, no model)         ║"
	@echo "╚══════════════════════════════════════════════╝"
	$(PYTEST) tests/test_codebooks.py tests/test_quantisers.py \
	          tests/test_kv_cache.py tests/test_engine_utils.py \
	          -m "not gpu and not integration" \
	          --tb=short -q
	@echo "✅ Unit tests passed"

# ── Smoke tests (requires running server) ────────────────────────────────────

server-small:
	@echo "Starting server with small model on port $(PORT)..."
	MODEL_NAME=$(SMALL_MODEL) \
	DEFAULT_BITS=3.5 \
	DEVICE_MAP=cpu \
	PORT=$(PORT) \
	$(PYTHON) -m uvicorn app.server:app \
		--host 0.0.0.0 --port $(PORT) --workers 1 &
	@echo "Waiting for server to be ready..."
	@for i in $$(seq 1 60); do \
		curl -sf http://localhost:$(PORT)/ready > /dev/null 2>&1 && break; \
		sleep 5; \
	done
	@curl -sf http://localhost:$(PORT)/ready > /dev/null || \
		(echo "❌ Server failed to start" && exit 1)
	@echo "✅ Server ready"

test-smoke:
	@echo "╔══════════════════════════════════════════════╗"
	@echo "║  Layer 2: Smoke tests (requires server)      ║"
	@echo "╚══════════════════════════════════════════════╝"
	TEST_SERVER_URL=$(SERVER_URL) \
	$(PYTEST) tests/test_server_integration.py \
	          -m "integration and not slow" \
	          --tb=short -q
	@echo "✅ Smoke tests passed"

test-smoke-full:
	@echo "Running all integration tests including slow ones..."
	TEST_SERVER_URL=$(SERVER_URL) \
	$(PYTEST) tests/test_server_integration.py \
	          -m integration \
	          --tb=short -v

# ── GPU end-to-end tests ──────────────────────────────────────────────────────

test-gpu:
	@echo "╔══════════════════════════════════════════════╗"
	@echo "║  Layer 3: GPU e2e tests (8B model)           ║"
	@echo "╚══════════════════════════════════════════════╝"
	TEST_MODEL=$(SMALL_MODEL) \
	$(PYTEST) tests/test_gpu_e2e.py \
	          -m gpu \
	          --tb=short -v
	@echo "✅ GPU tests passed"

test-gpu-70b:
	@echo "╔══════════════════════════════════════════════╗"
	@echo "║  Layer 3: GPU e2e tests (70B model) — slow  ║"
	@echo "╚══════════════════════════════════════════════╝"
	TEST_MODEL=$(LARGE_MODEL) \
	$(PYTEST) tests/test_gpu_e2e.py \
	          -m gpu \
	          --tb=short -v
	@echo "✅ GPU 70B tests passed"

# ── Combined targets ──────────────────────────────────────────────────────────

test-all: test-unit test-smoke
	@echo ""
	@echo "✅ All non-GPU tests passed — ready for GPU validation"

test-release: test-unit test-smoke test-gpu
	@echo ""
	@echo "╔══════════════════════════════════════════════╗"
	@echo "║  ✅  RELEASE GATE PASSED                     ║"
	@echo "╚══════════════════════════════════════════════╝"

# ── Code quality ─────────────────────────────────────────────────────────────

lint:
	$(PYTHON) -m py_compile turboquant_corrected.py
	$(PYTHON) -m py_compile app/server.py
	$(PYTHON) -m py_compile app/engine.py
	$(PYTHON) -m py_compile app/config.py
	@echo "✅ All files compile clean"

# ── Housekeeping ──────────────────────────────────────────────────────────────

clean:
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name ".pytest_cache" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.tmp" -delete

help:
	@echo "TurboQuant Test Runner"
	@echo ""
	@echo "Quick start (no GPU):"
	@echo "  make install-dev          Install test dependencies"
	@echo "  make test-unit            Run unit tests (~60s, no model)"
	@echo ""
	@echo "With server (CPU, small model):"
	@echo "  make server-small         Start server with 1B/8B model on CPU"
	@echo "  make test-smoke           Run smoke tests against running server"
	@echo ""
	@echo "With GPU:"
	@echo "  make test-gpu             GPU e2e with 8B model"
	@echo "  make test-gpu-70b         GPU e2e with 70B model (release gate)"
	@echo ""
	@echo "Release gate:"
	@echo "  make test-release         Unit + smoke + GPU (full release gate)"
	@echo ""
	@echo "Options:"
	@echo "  SERVER_URL=http://...     Override server URL (default: localhost:8000)"
	@echo "  SMALL_MODEL=...           Small model for GPU tests (default: 8B)"
	@echo "  LARGE_MODEL=...           Large model for 70B tests"
	@echo "  PORT=...                  Server port (default: 8000)"
