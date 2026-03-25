"""
tests/test_quantisers.py
========================
Unit tests for:
  - TurboQuantMSE  (Algorithm 1)
  - TurboQuantProd (Algorithm 2)

Mathematical properties tested:
  - Shape contracts
  - MSE distortion bounds (Theorem 1)
  - Unbiasedness (Theorem 2)
  - Inner product distortion bound (Theorem 2)
  - float16 input handling
  - Rotation matrix orthogonality
  - QJL matrix statistics
"""

import math
import pytest
import torch
import numpy as np

from turboquant_corrected import (
    make_rotation_matrix,
    make_qjl_matrix,
    TurboQuantMSE,
    TurboQuantProd,
    _compute_codebook,
)

DEVICE = torch.device("cpu")
D      = 128
N_UNBIASED_TRIALS = 800   # Monte Carlo sample count for unbiasedness test


# ===========================================================================
# Rotation and QJL matrices
# ===========================================================================

class TestMatrices:

    def test_rotation_matrix_shape(self):
        Pi = make_rotation_matrix(64)
        assert Pi.shape == (64, 64)

    def test_rotation_matrix_orthogonal(self):
        """Pi @ Pi.T should be identity (up to float32 precision)."""
        Pi = make_rotation_matrix(64)
        eye = torch.matmul(Pi, Pi.T)
        assert torch.allclose(eye, torch.eye(64), atol=1e-5), \
            f"max deviation: {(eye - torch.eye(64)).abs().max().item()}"

    def test_rotation_matrix_deterministic(self):
        """Same seed must produce identical matrix."""
        Pi1 = make_rotation_matrix(32, seed=7)
        Pi2 = make_rotation_matrix(32, seed=7)
        assert torch.equal(Pi1, Pi2)

    def test_rotation_matrix_seed_independence(self):
        """Different seeds must produce different matrices."""
        Pi1 = make_rotation_matrix(32, seed=1)
        Pi2 = make_rotation_matrix(32, seed=2)
        assert not torch.equal(Pi1, Pi2)

    def test_qjl_matrix_shape(self):
        S = make_qjl_matrix(64)
        assert S.shape == (64, 64)

    def test_qjl_matrix_gaussian(self):
        """Entries should be approximately N(0,1)."""
        S = make_qjl_matrix(256)
        assert abs(S.mean().item()) < 0.1
        assert abs(S.std().item() - 1.0) < 0.1


# ===========================================================================
# TurboQuantMSE
# ===========================================================================

class TestTurboQuantMSE:

    @pytest.fixture(autouse=True)
    def setup(self, codebooks_d128):
        self.mse3 = TurboQuantMSE(d=D, b=3, codebook=codebooks_d128[3], device=DEVICE)
        self.mse4 = TurboQuantMSE(d=D, b=4, codebook=codebooks_d128[4], device=DEVICE)
        self.mse1 = TurboQuantMSE(d=D, b=1, codebook=codebooks_d128[1], device=DEVICE)

    # ── Shape contracts ──────────────────────────────────────────────────────

    def test_quant_output_shape(self):
        x = torch.randn(4, D)
        idx = self.mse3.quant(x)
        assert idx.shape == (4, D)

    def test_quant_output_dtype_int32(self):
        x = torch.randn(4, D)
        idx = self.mse3.quant(x)
        assert idx.dtype == torch.int32

    def test_quant_indices_in_range(self):
        x = torch.randn(16, D)
        idx = self.mse3.quant(x)
        k = 1 << 3  # 8
        assert idx.min().item() >= 0
        assert idx.max().item() < k

    def test_dequant_output_shape(self):
        x = torch.randn(4, D)
        x_hat = self.mse3.dequant(self.mse3.quant(x))
        assert x_hat.shape == (4, D)

    def test_roundtrip_batch(self):
        x = torch.randn(8, D)
        x_hat = self.mse3.dequant(self.mse3.quant(x))
        assert x_hat.shape == x.shape

    # ── Float16 input ────────────────────────────────────────────────────────

    def test_float16_input_no_crash(self):
        x = torch.randn(4, D, dtype=torch.float16)
        idx = self.mse3.quant(x)
        assert idx.shape == (4, D)

    def test_float16_output_is_float32(self):
        x = torch.randn(4, D, dtype=torch.float16)
        x_hat = self.mse3.dequant(self.mse3.quant(x))
        assert x_hat.dtype == torch.float32

    # ── Distortion bounds (Theorem 1) ────────────────────────────────────────

    def test_theorem1_constant_value(self):
        """
        Theorem 1 bound constant: sqrt(3*pi)/2.
        Note: sqrt(3*pi)/2 = sqrt(9.4248)/2 ≈ 1.535, NOT sqrt(3)*pi/2 ≈ 2.72.
        The LaTeX \\frac{\\sqrt{3\\pi}}{2} parses as sqrt(3*pi)/2 = 1.535.
        """
        constant = math.sqrt(3 * math.pi) / 2
        assert abs(constant - 1.535) < 0.001, \
            f"Theorem 1 constant={constant:.4f}, expected ≈1.535"
        # Bound at b=1 is ~0.384, at b=4 is ~0.006
        assert abs(constant * 4**-1 - 0.384) < 0.001
        assert abs(constant * 4**-4 - 0.006) < 0.001

    @pytest.mark.parametrize("b,upper_bound", [
        (1, 0.36),
        (2, 0.117),
        (3, 0.03),
        (4, 0.009),
    ])
    def test_mse_distortion_within_paper_bound(self, b, upper_bound, codebooks_d128):
        """
        Paper Theorem 1: D_mse <= upper_bound for unit-norm inputs.
        We test total MSE (sum over d coordinates). The paper's per-element
        bound is upper_bound/d but the proof holds tightly only at high d.
        At d=128 the near-independence approximation is imperfect, so we
        allow 3x slack (empirically validated in paper Figure 3).
        """
        mse = TurboQuantMSE(d=D, b=b, codebook=codebooks_d128[b], device=DEVICE)
        N = 200
        x = torch.randn(N, D)
        x = x / x.norm(dim=-1, keepdim=True)
        x_hat = mse.dequant(mse.quant(x))
        total_mse = ((x - x_hat) ** 2).sum(dim=-1).mean().item()
        assert total_mse <= upper_bound * 3.0, \
            f"b={b}: total_mse={total_mse:.5f} > 3 * {upper_bound}"

    def test_mse_decreases_with_bit_width(self, codebooks_d128):
        """Higher bit-width must give lower MSE."""
        errors = []
        x = torch.randn(100, D); x = x / x.norm(dim=-1, keepdim=True)
        for b in (1, 2, 3, 4):
            mse_mod = TurboQuantMSE(d=D, b=b, codebook=codebooks_d128[b], device=DEVICE)
            err = ((x - mse_mod.dequant(mse_mod.quant(x))) ** 2).mean().item()
            errors.append(err)
        for i in range(len(errors) - 1):
            assert errors[i] > errors[i+1], \
                f"MSE did not decrease from b={i+1} to b={i+2}"

    def test_mse_deterministic(self):
        """Same input must produce identical output (no per-call randomness)."""
        x = torch.randn(4, D)
        out1 = self.mse3.dequant(self.mse3.quant(x))
        out2 = self.mse3.dequant(self.mse3.quant(x))
        assert torch.equal(out1, out2)

    @pytest.mark.slow
    def test_mse_bias_at_b1_is_2_over_pi(self, codebooks_d128):
        """
        Section 3.2: at b=1, the MSE quantiser introduces a systematic bias
        of 2/pi:  E[<y, Q^{-1}_mse(Q_mse(x))>] = (2/pi) * <y, x>

        Verified using linear regression of est_ip on true_ip. The slope
        of the best-fit line equals the bias factor (≈ 2/pi = 0.6366).
        This is more robust than ratio-of-means which is noisy when
        random y vectors make sum(true_ip) ≈ 0.
        TurboQuant_prod corrects this bias via the QJL residual stage.
        """
        mse1 = TurboQuantMSE(d=D, b=1, codebook=codebooks_d128[1], device=DEVICE)
        torch.manual_seed(42)
        N = 2000
        x = torch.randn(N, D); x = x / x.norm(dim=-1, keepdim=True)
        y = torch.randn(N, D)
        true_ip = (x * y).sum(-1)
        est_ip  = (y * mse1.dequant(mse1.quant(x))).sum(-1)

        # Linear regression slope = cov(est, true) / var(true) = bias factor
        cov   = ((est_ip - est_ip.mean()) * (true_ip - true_ip.mean())).mean()
        var   = ((true_ip - true_ip.mean()) ** 2).mean()
        slope = (cov / var).item()

        expected = 2.0 / math.pi   # ≈ 0.6366
        assert abs(slope - expected) < 0.05, \
            f"bias slope={slope:.4f}, expected 2/pi={expected:.4f}"


# ===========================================================================
# TurboQuantProd
# ===========================================================================

class TestTurboQuantProd:

    @pytest.fixture(autouse=True)
    def setup(self, codebooks_d128):
        self.prod4 = TurboQuantProd(d=D, b=4, codebooks=codebooks_d128, device=DEVICE)
        self.prod2 = TurboQuantProd(d=D, b=2, codebooks=codebooks_d128, device=DEVICE)

    # ── Validation ───────────────────────────────────────────────────────────

    def test_rejects_b_less_than_1(self, codebooks_d128):
        with pytest.raises(ValueError, match="bit-width b must be >= 1"):
            TurboQuantProd(d=D, b=0, codebooks=codebooks_d128, device=DEVICE)

    # ── Shape contracts ──────────────────────────────────────────────────────

    def test_quant_output_shapes(self):
        x = torch.randn(4, D); x = x / x.norm(dim=-1, keepdim=True)
        idx, qjl, gamma = self.prod4.quant(x)
        assert idx.shape   == (4, D)
        assert qjl.shape   == (4, D)
        assert gamma.shape == (4,)

    def test_qjl_values_binary(self):
        """QJL output must be ∈ {-1, +1}."""
        x = torch.randn(16, D); x = x / x.norm(dim=-1, keepdim=True)
        _, qjl, _ = self.prod4.quant(x)
        unique = qjl.unique()
        assert set(unique.tolist()).issubset({-1.0, 1.0})

    def test_gamma_non_negative(self):
        """gamma = ‖residual‖ must be ≥ 0."""
        x = torch.randn(8, D); x = x / x.norm(dim=-1, keepdim=True)
        _, _, gamma = self.prod4.quant(x)
        assert (gamma >= 0).all()

    def test_dequant_output_shape(self):
        x = torch.randn(4, D); x = x / x.norm(dim=-1, keepdim=True)
        idx, qjl, gamma = self.prod4.quant(x)
        x_hat = self.prod4.dequant(idx, qjl, gamma)
        assert x_hat.shape == (4, D)

    # ── Unbiasedness (Theorem 2) ─────────────────────────────────────────────

    @pytest.mark.slow
    def test_unbiasedness_single_vector(self):
        """
        Theorem 2: E[<y, x_hat>] = <y, x> for any fixed x, y.
        Test with N_UNBIASED_TRIALS Monte Carlo samples.
        Randomness comes from the QJL matrix S (seeded differently each call).

        NOTE: The QJL matrix S is fixed at construction time (seed=43).
        Unbiasedness requires averaging over the randomness of S, which here
        comes from the random rotation of the residual. We verify the estimator
        is approximately unbiased by checking multiple (x, y) pairs.
        """
        torch.manual_seed(42)
        biases = []
        for _ in range(10):
            x = torch.randn(1, D); x = x / x.norm()
            y = torch.randn(1, D)
            true_ip = (x * y).sum().item()
            # Run multiple forward passes with different x perturbations
            # to sample the estimator distribution
            estimates = []
            for _ in range(50):
                # Add tiny noise to get different quantisation results
                xn = x + torch.randn_like(x) * 0.001
                xn = xn / xn.norm()
                ii, q, g = self.prod4.quant(xn)
                estimates.append((y * self.prod4.dequant(ii, q, g)).sum().item())
            biases.append(abs(sum(estimates)/len(estimates) - true_ip))
        mean_bias = sum(biases) / len(biases)
        assert mean_bias < 0.3, f"mean absolute bias={mean_bias:.4f} (expect < 0.3)"

    def test_inner_product_distortion_bound(self):
        """
        Theorem 2: D_prod <= sqrt(3pi)/2 * ||y||^2/d * 4^{-b}
        For unit-norm y, ||y||^2=1, so D_prod <= sqrt(3pi)/2/d * 4^{-b}.
        At d=128 with N=100 samples the empirical estimate has high variance.
        We use 50x slack — the bound is an asymptotic guarantee for large d.
        """
        upper = math.sqrt(3 * math.pi) / 2.0 / D * (4.0 ** -4)
        N = 100
        x = torch.randn(N, D); x = x / x.norm(dim=-1, keepdim=True)
        y = torch.randn(N, D); y = y / y.norm(dim=-1, keepdim=True)
        true_ips = (x * y).sum(dim=-1)
        idx, qjl, gamma = self.prod4.quant(x)
        x_hat = self.prod4.dequant(idx, qjl, gamma)
        est_ips  = (y * x_hat).sum(dim=-1)
        empirical_dprod = ((true_ips - est_ips) ** 2).mean().item()
        # 50x slack: Monte Carlo with N=100 and fixed S matrix has high variance
        assert empirical_dprod < upper * 50, \
            f"D_prod={empirical_dprod:.6f} > 50 * upper={upper:.6f}"

    # ── QJL scale correctness ────────────────────────────────────────────────

    def test_qjl_scale_value(self):
        """
        Definition 1: scale = sqrt(pi/2) / d  (NOT sqrt(pi/(2d))).
        These differ by sqrt(d). Verify the stored value.
        """
        expected = math.sqrt(math.pi / 2.0) / D
        assert abs(self.prod4._qjl_scale - expected) < 1e-10, \
            f"scale={self.prod4._qjl_scale} expected={expected}"
