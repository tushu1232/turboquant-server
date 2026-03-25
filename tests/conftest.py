"""
conftest.py — shared pytest fixtures for TurboQuant test suite.

Fixture tiers:
  d32 / d128  — small/standard codebooks, CPU only, no model
  server_app  — FastAPI test client with mocked engine (no model weights)
  live_server — requires a running server at TEST_SERVER_URL
"""

import os
import sys
import math
import tempfile
import pytest
import torch
import numpy as np

# Make project root importable
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "app"))

from turboquant_corrected import (
    _compute_codebook,
    load_codebooks,
    make_rotation_matrix,
    make_qjl_matrix,
    TurboQuantMSE,
    TurboQuantProd,
    TurboQuantKV,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TEST_SERVER_URL = os.getenv("TEST_SERVER_URL", "http://localhost:8000")
DEVICE          = torch.device("cpu")   # all unit tests run on CPU


# ---------------------------------------------------------------------------
# Codebook fixtures (computed once per session)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def codebooks_d32():
    """Codebooks for d=32 — fast to compute, used for shape/logic tests."""
    return {b: _compute_codebook(32, b) for b in range(1, 5)}


@pytest.fixture(scope="session")
def codebooks_d128():
    """Codebooks for d=128 (standard head_dim) — used for fidelity tests."""
    return {b: _compute_codebook(128, b) for b in range(1, 5)}


# ---------------------------------------------------------------------------
# Module fixtures built on codebooks
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def mse_d128(codebooks_d128):
    return TurboQuantMSE(d=128, b=3, codebook=codebooks_d128[3], device=DEVICE)


@pytest.fixture(scope="session")
def prod_d128(codebooks_d128):
    return TurboQuantProd(d=128, b=4, codebooks=codebooks_d128, device=DEVICE)


@pytest.fixture(scope="session")
def kv_35_d128(codebooks_d128):
    # n_outliers=64 achieves exactly 3.5-bit for head_dim=128
    return TurboQuantKV(
        head_dim=128, bits=3.5, codebooks=codebooks_d128, device=DEVICE, n_outliers=64
    )


@pytest.fixture(scope="session")
def kv_25_d128(codebooks_d128):
    # n_outliers=64 achieves exactly 2.5-bit for head_dim=128
    return TurboQuantKV(
        head_dim=128, bits=2.5, codebooks=codebooks_d128, device=DEVICE, n_outliers=64
    )


# ---------------------------------------------------------------------------
# Temporary codebook file fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_codebook_path():
    """Yield a fresh temp path, delete after test."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name
    os.unlink(path)       # start truly empty
    yield path
    if os.path.exists(path):
        os.unlink(path)
    tmp = path + ".tmp"
    if os.path.exists(tmp):
        os.unlink(tmp)


# ---------------------------------------------------------------------------
# Live-server fixture (integration / GPU tests)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def live_client():
    """
    httpx client pointing at a running server.
    Skip the test if the server is not reachable.
    """
    import httpx
    client = httpx.Client(base_url=TEST_SERVER_URL, timeout=120)
    try:
        r = client.get("/health")
        r.raise_for_status()
    except Exception:
        pytest.skip(f"Server not reachable at {TEST_SERVER_URL}")
    yield client
    client.close()
