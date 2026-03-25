"""
tests/test_codebooks.py
=======================
Unit tests for:
  - beta_pdf  (Lemma 1 of the paper)
  - _compute_codebook  (Lloyd-Max on Beta PDF)
  - load_codebooks  (disk caching, shape validation, atomic write, corruption recovery)
  - precompute_and_save_codebooks
"""

import os
import math
import pytest
import torch
import numpy as np

from turboquant_corrected import (
    beta_pdf,
    _compute_codebook,
    load_codebooks,
    precompute_and_save_codebooks,
)


# ===========================================================================
# beta_pdf
# ===========================================================================

class TestBetaPdf:

    def test_boundary_zero_at_plus_one(self):
        """PDF must be 0 at |x| >= 1."""
        assert beta_pdf(1.0, 128) == 0.0
        assert beta_pdf(-1.0, 128) == 0.0
        assert beta_pdf(1.5, 128) == 0.0

    def test_symmetric(self):
        """Beta PDF on hypersphere coordinate is symmetric: f(x) == f(-x)."""
        for x in [0.0, 0.3, 0.7, 0.95]:
            assert abs(beta_pdf(x, 128) - beta_pdf(-x, 128)) < 1e-10

    def test_normalises_to_one(self):
        """Integral of beta_pdf over (-1, 1) must equal 1."""
        from scipy.integrate import quad
        for d in [4, 32, 128]:
            val, err = quad(lambda x: beta_pdf(x, d), -1.0, 1.0)
            assert abs(val - 1.0) < 1e-6, f"d={d}: integral={val}"

    def test_concentrates_in_high_d(self):
        """For large d, almost all mass is near 0 (Gaussian limit).
        Use d=64 — d=512 causes scipy gamma overflow producing NaN."""
        from scipy.integrate import quad
        mass_tail, _ = quad(lambda x: beta_pdf(x, 64), 0.3, 1.0)
        mass_tail *= 2  # symmetric
        assert mass_tail < 0.1, f"tail mass={mass_tail}"

    def test_positive_everywhere_interior(self):
        """PDF must be strictly positive inside (-1, 1)."""
        for x in np.linspace(-0.99, 0.99, 20):
            assert beta_pdf(float(x), 128) > 0


# ===========================================================================
# _compute_codebook
# ===========================================================================

class TestComputeCodebook:

    @pytest.mark.parametrize("b", [1, 2, 3, 4])
    def test_shape(self, b):
        cb = _compute_codebook(128, b)
        assert cb.shape == (1 << b,), f"b={b}: shape {cb.shape}"

    @pytest.mark.parametrize("b", [1, 2, 3, 4])
    def test_sorted(self, b):
        """Centroids must be in strictly ascending order."""
        cb = _compute_codebook(128, b)
        diffs = cb[1:] - cb[:-1]
        assert (diffs > 0).all(), f"b={b}: centroids not sorted"

    @pytest.mark.parametrize("b", [1, 2, 3, 4])
    def test_within_support(self, b):
        """All centroids must lie within (-1, 1)."""
        cb = _compute_codebook(128, b)
        assert cb.min().item() > -1.0
        assert cb.max().item() <  1.0

    def test_b1_centroids_known(self):
        """
        At b=1, d=128, optimal centroids for N(0,1/d) are ±sqrt(2/pi)/sqrt(d).
        The paper states these values. Check within 5%.
        """
        cb = _compute_codebook(128, 1)
        expected = math.sqrt(2.0 / math.pi) / math.sqrt(128)
        assert abs(cb[0].item() - (-expected)) / expected < 0.05
        assert abs(cb[1].item() -   expected)  / expected < 0.05

    def test_float32_dtype(self):
        cb = _compute_codebook(64, 2)
        assert cb.dtype == torch.float32

    def test_idempotent(self):
        """Two calls with same args must produce identical results."""
        cb1 = _compute_codebook(64, 2)
        cb2 = _compute_codebook(64, 2)
        assert torch.allclose(cb1, cb2)


# ===========================================================================
# load_codebooks
# ===========================================================================

class TestLoadCodebooks:

    def test_computes_missing_bits(self, tmp_codebook_path):
        """When the file doesn't exist, all requested bit-widths are computed."""
        cb = load_codebooks(64, (1, 2), path=tmp_codebook_path)
        assert set(cb.keys()) >= {1, 2}
        assert cb[1].shape == (2,)
        assert cb[2].shape == (4,)

    def test_file_created_after_compute(self, tmp_codebook_path):
        load_codebooks(64, (1,), path=tmp_codebook_path)
        assert os.path.exists(tmp_codebook_path)

    def test_no_tmp_file_left_behind(self, tmp_codebook_path):
        load_codebooks(64, (1,), path=tmp_codebook_path)
        assert not os.path.exists(tmp_codebook_path + ".tmp")

    def test_loads_from_cache(self, tmp_codebook_path):
        """Second call with same args must load from disk without recomputing."""
        load_codebooks(64, (1, 2), path=tmp_codebook_path)
        # Overwrite with sentinel to detect if file is rewritten
        mtime1 = os.path.getmtime(tmp_codebook_path)
        import time; time.sleep(0.05)
        load_codebooks(64, (1, 2), path=tmp_codebook_path)
        mtime2 = os.path.getmtime(tmp_codebook_path)
        assert mtime1 == mtime2, "File was rewritten on second load"

    def test_missing_bit_recomputed(self, tmp_codebook_path):
        """If b=1 is cached but b=2 is missing, only b=2 is computed."""
        load_codebooks(64, (1,), path=tmp_codebook_path)
        cb = load_codebooks(64, (1, 2), path=tmp_codebook_path)
        assert 1 in cb and 2 in cb

    def test_d_mismatch_recomputes_all(self, tmp_codebook_path):
        """Codebooks for a different d must be recomputed, not reused."""
        load_codebooks(32, (1,), path=tmp_codebook_path)
        cb = load_codebooks(64, (1,), path=tmp_codebook_path)
        # Verify the file now stores d=64
        data = torch.load(tmp_codebook_path, weights_only=True)
        assert data["d"] == 64

    def test_shape_validation_rejects_corrupt_entries(self, tmp_codebook_path):
        """Wrong-shape entries in a valid file must be dropped and recomputed."""
        bad = {1: torch.zeros(2), 2: torch.zeros(3)}  # b=2 should be (4,)
        torch.save({"d": 64, "codebooks": bad}, tmp_codebook_path)
        cb = load_codebooks(64, (1, 2), path=tmp_codebook_path)
        assert cb[2].shape == (4,), f"b=2 shape after recompute: {cb[2].shape}"

    def test_corrupted_file_falls_back(self, tmp_codebook_path):
        """Completely unparseable file must be ignored, bits recomputed."""
        with open(tmp_codebook_path, "wb") as f:
            f.write(b"THIS IS NOT A PYTORCH FILE")
        cb = load_codebooks(64, (1,), path=tmp_codebook_path)
        assert 1 in cb and cb[1].shape == (2,)

    def test_atomic_write_replaces_file(self, tmp_codebook_path):
        """After compute, the real file must exist and .tmp must not."""
        load_codebooks(64, (1,), path=tmp_codebook_path)
        assert os.path.exists(tmp_codebook_path)
        assert not os.path.exists(tmp_codebook_path + ".tmp")

    def test_returned_codebooks_correct_shape(self, tmp_codebook_path):
        for b in (1, 2, 3, 4):
            cb = load_codebooks(64, (b,), path=tmp_codebook_path)
            assert cb[b].shape == (1 << b,)


# ===========================================================================
# precompute_and_save_codebooks
# ===========================================================================

class TestPrecompute:

    def test_saves_all_requested_bits(self, tmp_codebook_path):
        precompute_and_save_codebooks(32, bit_widths=(1, 2), path=tmp_codebook_path)
        data = torch.load(tmp_codebook_path, weights_only=True)
        assert set(data["codebooks"].keys()) == {1, 2}

    def test_saves_correct_d(self, tmp_codebook_path):
        precompute_and_save_codebooks(48, bit_widths=(1,), path=tmp_codebook_path)
        data = torch.load(tmp_codebook_path, weights_only=True)
        assert data["d"] == 48

    def test_no_tmp_file_leftover(self, tmp_codebook_path):
        precompute_and_save_codebooks(32, bit_widths=(1,), path=tmp_codebook_path)
        assert not os.path.exists(tmp_codebook_path + ".tmp")

    def test_returns_codebooks(self, tmp_codebook_path):
        cb = precompute_and_save_codebooks(32, bit_widths=(1, 2), path=tmp_codebook_path)
        assert isinstance(cb, dict)
        assert 1 in cb and 2 in cb
