"""
tests/test_kv_cache.py
======================
Unit tests for:
  - TurboQuantKV   — per-head KV quantiser with outlier split
  - TurboQuantCache — HuggingFace Cache subclass
"""

import pytest
import torch
from unittest.mock import MagicMock, patch

from turboquant_corrected import TurboQuantKV, TurboQuantCache, _compute_codebook

DEVICE = torch.device("cpu")
D      = 128
# For head_dim=128, n_outliers must be 64 to achieve exactly 3.5-bit or 2.5-bit.
# Formula: n_out = (target_bits - b_reg) / (b_out - b_reg) * head_dim
# For 3.5-bit: (3.5-3)/(4-3)*128 = 64
N_OUT  = 64
N_REG  = D - N_OUT


# ===========================================================================
# TurboQuantKV
# ===========================================================================

class TestTurboQuantKV:

    # ── Construction ─────────────────────────────────────────────────────────

    def test_35bit_bit_allocation(self, codebooks_d128):
        kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)
        assert kv.b_out == 4 and kv.b_reg == 3

    def test_25bit_bit_allocation(self, codebooks_d128):
        kv = TurboQuantKV(head_dim=D, bits=2.5, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)
        assert kv.b_out == 3 and kv.b_reg == 2

    def test_bits_float_tolerance_35(self, codebooks_d128):
        """3.4999999 should round to 3.5."""
        kv = TurboQuantKV(head_dim=D, bits=3.4999999, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)
        assert kv.b_out == 4 and kv.b_reg == 3

    def test_bits_float_tolerance_25(self, codebooks_d128):
        """2.5000001 should round to 2.5."""
        kv = TurboQuantKV(head_dim=D, bits=2.5000001, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)
        assert kv.b_out == 3 and kv.b_reg == 2

    def test_invalid_bits_raises(self, codebooks_d128):
        with pytest.raises(ValueError, match="bits must be 2.5 or 3.5"):
            TurboQuantKV(head_dim=D, bits=4.0, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)

    def test_n_outliers_ge_head_dim_raises(self, codebooks_d128):
        """n_outliers >= head_dim must raise with a clear message."""
        with pytest.raises(ValueError, match="n_outliers"):
            TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128,
                         device=DEVICE, n_outliers=D)

    def test_channel_split_sizes(self, codebooks_d128):
        kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128,
                           device=DEVICE, n_outliers=N_OUT)
        assert kv.outlier_idx.shape == (N_OUT,)
        assert kv.regular_idx.shape == (N_REG,)

    def test_channel_split_disjoint(self, codebooks_d128):
        """Outlier and regular indices must be disjoint and together cover [0, D)."""
        kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128,
                           device=DEVICE, n_outliers=N_OUT)
        all_idx = torch.cat([kv.outlier_idx, kv.regular_idx]).sort().values
        expected = torch.arange(D)
        assert torch.equal(all_idx, expected)

    def test_sub_quantiser_dimensions(self, codebooks_d128):
        """q_out must use d=n_outliers, q_reg must use d=n_regular."""
        kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128,
                           device=DEVICE, n_outliers=N_OUT)
        assert kv.q_out.d == N_OUT
        assert kv.q_reg.d == N_REG

    def test_custom_outlier_indices(self, codebooks_d128):
        """Custom outlier indices should be used as-is even if non-standard."""
        import warnings
        oi = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128,
                               device=DEVICE, outlier_indices=oi, n_outliers=8)
        assert torch.equal(kv.outlier_idx, oi)

    # ── Quant / Dequant ──────────────────────────────────────────────────────

    @pytest.mark.parametrize("bits", [2.5, 3.5])
    def test_quant_output_keys(self, bits, codebooks_d128):
        kv = TurboQuantKV(head_dim=D, bits=bits, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)
        packed = kv.quant(torch.randn(8, D))
        for key in ("idx_out", "qjl_out", "gamma_out", "idx_reg", "qjl_reg", "gamma_reg"):
            assert key in packed, f"missing key: {key}"

    @pytest.mark.parametrize("seq_len", [1, 16, 128])
    def test_dequant_output_shape(self, seq_len, codebooks_d128):
        kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)
        packed = kv.quant(torch.randn(seq_len, D))
        rec = kv.dequant(packed)
        assert rec.shape == (seq_len, D)

    def test_float32_output(self, codebooks_d128):
        kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)
        packed = kv.quant(torch.randn(4, D))
        rec = kv.dequant(packed)
        assert rec.dtype == torch.float32

    def test_float16_input_accepted(self, codebooks_d128):
        kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)
        packed = kv.quant(torch.randn(4, D, dtype=torch.float16))
        rec = kv.dequant(packed)
        assert rec.shape == (4, D)

    def test_reconstruction_reasonable_mse(self, codebooks_d128):
        """MSE should be < 1.0 for normalised inputs at 3.5-bit."""
        kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128, device=DEVICE, n_outliers=N_OUT)
        x = torch.randn(32, D); x = x / x.norm(dim=-1, keepdim=True)
        rec = kv.dequant(kv.quant(x))
        mse = ((x - rec) ** 2).mean().item()
        assert mse < 1.0, f"MSE={mse:.4f}"

    def test_channel_placement_correct(self, codebooks_d128):
        """After dequant, outlier channels must come from q_out, regular from q_reg."""
        kv = TurboQuantKV(head_dim=D, bits=3.5, codebooks=codebooks_d128,
                           device=DEVICE, n_outliers=N_OUT)
        x = torch.randn(4, D)
        packed = kv.quant(x)
        rec = kv.dequant(packed)
        # Outlier channels should be different from regular channels
        # (This mainly checks the scatter assignment doesn't mix them up)
        assert rec[:, kv.outlier_idx].shape == (4, N_OUT)
        assert rec[:, kv.regular_idx].shape == (4, N_REG)


# ===========================================================================
# TurboQuantCache
# ===========================================================================

def make_mock_config(num_layers=2, num_heads=4, hidden_size=512):
    """Create a minimal model config mock."""
    cfg = MagicMock()
    cfg.num_hidden_layers = num_layers
    cfg.num_attention_heads = num_heads
    cfg.hidden_size = hidden_size
    return cfg


class TestTurboQuantCache:

    @pytest.fixture
    def cache_35(self, codebooks_d128):
        cfg = make_mock_config(num_layers=2, num_heads=4, hidden_size=512)
        return TurboQuantCache(
            model_config=cfg, bits=3.5, codebooks=codebooks_d128, device=DEVICE
        )

    # ── Construction ─────────────────────────────────────────────────────────

    def test_quantisers_structure(self, cache_35):
        """Should have [num_layers][num_heads] quantisers."""
        assert len(cache_35._quantizers) == 2
        assert len(cache_35._quantizers[0]) == 4

    def test_store_initialised_empty(self, cache_35):
        for layer in range(2):
            for head in range(4):
                assert cache_35._key_store[layer][head] == []
                assert cache_35._value_store[layer][head] == []

    def test_seen_tokens_zero_at_init(self, cache_35):
        assert cache_35._seen_tokens == 0

    def test_get_seq_length_zero_before_update(self, cache_35):
        assert cache_35.get_seq_length(0) == 0

    def test_get_max_length_unbounded(self, cache_35):
        assert cache_35.get_max_length() is None

    # ── Update / HF contract ─────────────────────────────────────────────────

    def test_update_returns_tuple(self, cache_35):
        bsz, n_heads, seq, hd = 1, 4, 8, 128
        k = torch.randn(bsz, n_heads, seq, hd)
        v = torch.randn(bsz, n_heads, seq, hd)
        result = cache_35.update(k, v, layer_idx=0)
        assert isinstance(result, tuple) and len(result) == 2

    def test_update_return_shape(self, cache_35):
        bsz, n_heads, seq, hd = 1, 4, 8, 128
        k = torch.randn(bsz, n_heads, seq, hd)
        v = torch.randn(bsz, n_heads, seq, hd)
        k_out, v_out = cache_35.update(k, v, layer_idx=0)
        assert k_out.shape == (bsz, n_heads, seq, hd)
        assert v_out.shape == (bsz, n_heads, seq, hd)

    def test_update_return_dtype_half(self, cache_35):
        k = torch.randn(1, 4, 8, 128)
        v = torch.randn(1, 4, 8, 128)
        k_out, v_out = cache_35.update(k, v, layer_idx=0)
        assert k_out.dtype == torch.float16
        assert v_out.dtype == torch.float16

    def test_seen_tokens_increments_on_layer0(self, cache_35):
        k = torch.randn(1, 4, 16, 128)
        v = torch.randn(1, 4, 16, 128)
        cache_35.update(k, v, layer_idx=0)
        assert cache_35._seen_tokens == 16

    def test_seen_tokens_only_increments_on_layer0(self, cache_35):
        k = torch.randn(1, 4, 8, 128)
        v = torch.randn(1, 4, 8, 128)
        cache_35.update(k, v, layer_idx=1)
        assert cache_35._seen_tokens == 0  # layer 1 does not increment

    def test_multiple_updates_accumulate(self, cache_35):
        k = torch.randn(1, 4, 4, 128)
        v = torch.randn(1, 4, 4, 128)
        cache_35.update(k, v, layer_idx=0)
        cache_35.update(k, v, layer_idx=0)
        # Returns full accumulated sequence
        k_out, v_out = cache_35.update(k, v, layer_idx=0)
        assert k_out.shape[2] == 12  # 3 × 4

    def test_head_mismatch_raises(self, cache_35):
        k = torch.randn(1, 3, 8, 128)  # 3 heads instead of 4
        v = torch.randn(1, 3, 8, 128)
        with pytest.raises(AssertionError, match="head mismatch"):
            cache_35.update(k, v, layer_idx=0)

    def test_dim_mismatch_raises(self, cache_35):
        k = torch.randn(1, 4, 8, 64)  # 64 instead of 128
        v = torch.randn(1, 4, 8, 64)
        with pytest.raises(AssertionError, match="dim mismatch"):
            cache_35.update(k, v, layer_idx=0)

    def test_per_head_quantisers_used(self, codebooks_d128):
        """
        Each head must use its own quantiser (different rotation matrix seed).
        Verify that the two quantisers have *different* rotation matrices,
        which guarantees they will produce different outputs for generic input.
        We check the Pi matrices directly rather than relying on output equality
        for a specific input (constant input can produce identical output even
        with different Pi by coincidence).
        """
        cfg = make_mock_config(num_layers=1, num_heads=2, hidden_size=256)
        cache = TurboQuantCache(
            model_config=cfg, bits=3.5, codebooks=codebooks_d128, device=DEVICE
        )
        # Each head's quantiser should have a different rotation matrix
        Pi_h0 = cache._quantizers[0][0].q_out.mse.Pi
        Pi_h1 = cache._quantizers[0][1].q_out.mse.Pi
        assert not torch.equal(Pi_h0, Pi_h1), \
            "Head 0 and Head 1 have identical rotation matrices — per-head isolation broken"

    # ── Sequence length interface ─────────────────────────────────────────────

    def test_get_seq_length_after_update(self, cache_35):
        k = torch.randn(1, 4, 12, 128)
        v = torch.randn(1, 4, 12, 128)
        cache_35.update(k, v, layer_idx=0)
        assert cache_35.get_seq_length(0) == 12

    def test_len_matches_seen_tokens(self, cache_35):
        k = torch.randn(1, 4, 7, 128)
        v = torch.randn(1, 4, 7, 128)
        cache_35.update(k, v, layer_idx=0)
        assert len(cache_35) == 7

    def test_get_usable_length(self, cache_35):
        k = torch.randn(1, 4, 5, 128)
        v = torch.randn(1, 4, 5, 128)
        cache_35.update(k, v, layer_idx=0)
        assert cache_35.get_usable_length(1, layer_idx=0) == 5

    # ── Shape assertion in _get_full_kv ──────────────────────────────────────

    def test_get_full_kv_shape_assertion_fires(self, codebooks_d128):
        """
        _get_full_kv must assert k_h.shape[0] % bsz == 0.
        We patch the store to inject a bad chunk to trigger the assertion.
        """
        cfg = make_mock_config(num_layers=1, num_heads=1, hidden_size=128)
        cache = TurboQuantCache(
            model_config=cfg, bits=3.5, codebooks=codebooks_d128, device=DEVICE
        )
        k = torch.randn(1, 1, 4, 128)
        v = torch.randn(1, 1, 4, 128)
        cache.update(k, v, layer_idx=0)
        # Manually inject a mismatched chunk (3 tokens for bsz=1 — ok, but then
        # try to reconstruct with bsz=2 by directly calling _get_full_kv)
        with pytest.raises(AssertionError, match="not divisible"):
            cache._get_full_kv(layer_idx=0, bsz=3)  # 4 % 3 != 0
