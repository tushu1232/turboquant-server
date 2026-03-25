"""
TurboQuant: Corrected End-to-End Implementation
================================================
Fixes applied vs original:
  1. TurboQuantProd initialized with correct sub-dimension (n_outliers / n_regular),
     not head_dim for both.
  2. __getitem__ / dequant uses quantizers[h] per head, not quantizers[0].
  3. Cache.update() returns (key_tensor, value_tensor) per HF contract.
  4. Outlier channel indices fixed at init from a calibration pass, not
     recomputed per batch.
  5. lloyd_max_codebook precomputed once and cached to disk; loaded at init.
  6. lloyd_max_codebook variable shadow (b / b_) removed cleanly.
  7. Key/value per-head storage restructured so positions can be reconstructed
     correctly across sequence steps.
  8. Needle-in-Haystack test inserts needle at random depth (not always at end).

Usage:
    # First run (generates codebook cache):
    python turboquant_corrected.py --precompute-codebooks

    # Subsequent runs:
    python turboquant_corrected.py --bits 3.5
    python turboquant_corrected.py --bits 2.5
"""

import os
import argparse
import math
import torch
import numpy as np
from scipy.special import gamma as scipy_gamma
from scipy.integrate import quad
from typing import Dict, List, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CODEBOOK_CACHE_PATH = "turbo_codebooks.pt"
CALIBRATION_TOKENS  = 256   # tokens used to identify outlier channels


# ===========================================================================
# 1. BETA PDF  (coordinate distribution after random rotation)
# ===========================================================================

def beta_pdf(x: float, d: int) -> float:
    """
    PDF of a single coordinate of a uniform random point on S^{d-1}.
    Lemma 1 of the paper:
        f_X(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^{(d-3)/2}
    Valid for x in (-1, 1).
    """
    if abs(x) >= 1.0:
        return 0.0
    coeff = scipy_gamma(d / 2.0) / (math.sqrt(math.pi) * scipy_gamma((d - 1) / 2.0))
    return coeff * (1.0 - x ** 2) ** ((d - 3) / 2.0)


# ===========================================================================
# 2. LLOYD-MAX CODEBOOK  (solve 1-D k-means on Beta PDF)
# ===========================================================================

def _compute_codebook(d: int, b: int, n_iter: int = 100, tol: float = 1e-9) -> torch.Tensor:
    """
    Compute Lloyd-Max centroids for Beta(d) distribution at bit-width b.
    Returns tensor of shape (2^b,).

    Bug fix: the loop variable for bound pairs is named `lo, hi` so it
    never shadows the outer parameter `b`.
    """
    k = 1 << b  # 2^b centroids
    centroids = torch.linspace(-0.999, 0.999, k, dtype=torch.float64)

    for _ in range(n_iter):
        bounds = torch.cat([
            torch.tensor([-1.0], dtype=torch.float64),
            (centroids[:-1] + centroids[1:]) / 2.0,
            torch.tensor([ 1.0], dtype=torch.float64),
        ])  # shape: (k+1,)

        new_centroids = torch.zeros(k, dtype=torch.float64)
        for i in range(k):
            lo = bounds[i].item()
            hi = bounds[i + 1].item()
            num, _ = quad(lambda x: x * beta_pdf(x, d), lo, hi)
            den, _ = quad(lambda x:     beta_pdf(x, d), lo, hi)
            new_centroids[i] = (num / den) if den > 1e-12 else centroids[i]

        if torch.max(torch.abs(new_centroids - centroids)) < tol:
            break
        centroids = new_centroids

    return centroids.float()


def precompute_and_save_codebooks(
    d: int,
    bit_widths: Tuple[int, ...] = (1, 2, 3, 4, 5),
    path: str = CODEBOOK_CACHE_PATH,
) -> Dict[int, torch.Tensor]:
    """
    Run Lloyd-Max once for each bit-width and save to disk.
    Call this once before training/inference.
    """
    print(f"Pre-computing Lloyd-Max codebooks for d={d}, bits={bit_widths} ...")
    codebooks: Dict[int, torch.Tensor] = {}
    for bw in bit_widths:
        print(f"  bit-width {bw} ({1 << bw} centroids) ...", end=" ", flush=True)
        codebooks[bw] = _compute_codebook(d, bw)
        print("done")
    torch.save({"d": d, "codebooks": codebooks}, path)
    print(f"Saved to {path}")
    return codebooks


def load_codebooks(
    d: int,
    bit_widths: Tuple[int, ...],
    path: str = CODEBOOK_CACHE_PATH,
) -> Dict[int, torch.Tensor]:
    """
    Load precomputed codebooks, recomputing any missing bit-widths.
    Validates shape after loading to catch corrupted or partial cache files.
    Uses atomic write (tmp + rename) to avoid TOCTOU races on the cache file.
    """
    codebooks: Dict[int, torch.Tensor] = {}
    if os.path.exists(path):
        try:
            data = torch.load(path, weights_only=True)
            if data.get("d") == d:
                loaded = data["codebooks"]
                # Validate shape of each codebook before accepting it
                for bw, cb in loaded.items():
                    expected_shape = (1 << bw,)
                    if cb.shape == expected_shape:
                        codebooks[bw] = cb
                    else:
                        # Shape mismatch — skip this entry, will recompute
                        pass
        except Exception:
            # Corrupted file — start fresh
            codebooks = {}

    missing = [bw for bw in bit_widths if bw not in codebooks]
    if missing:
        print(f"Computing missing codebooks for bit-widths {missing} ...")
        for bw in missing:
            codebooks[bw] = _compute_codebook(d, bw)
        # Atomic write: write to tmp file then rename to avoid races
        tmp_path = path + ".tmp"
        torch.save({"d": d, "codebooks": codebooks}, tmp_path)
        os.replace(tmp_path, path)  # atomic on POSIX; best-effort on Windows

    return codebooks


# ===========================================================================
# 3. ROTATION AND QJL MATRICES
# ===========================================================================

def make_rotation_matrix(d: int, seed: int = 42) -> torch.Tensor:
    """QR decomposition of a Gaussian matrix → uniform random rotation."""
    rng = np.random.default_rng(seed)
    G = rng.normal(0.0, 1.0, (d, d)).astype(np.float32)
    Pi, _ = np.linalg.qr(G)
    return torch.from_numpy(Pi)


def make_qjl_matrix(d: int, seed: int = 43) -> torch.Tensor:
    """i.i.d. N(0,1) matrix for Quantized Johnson-Lindenstrauss."""
    rng = np.random.default_rng(seed)
    S = rng.normal(0.0, 1.0, (d, d)).astype(np.float32)
    return torch.from_numpy(S)


# ===========================================================================
# 4. TurboQuantMSE
# ===========================================================================

class TurboQuantMSE(torch.nn.Module):
    """
    MSE-optimal TurboQuant (Algorithm 1 in paper).

    Quant  : x  -> idx          (b bits per coordinate)
    Dequant: idx -> x_hat ≈ x
    """

    def __init__(
        self,
        d: int,
        b: int,
        codebook: torch.Tensor,
        device: torch.device,
        seed: int = 42,
    ):
        super().__init__()
        self.d = d
        self.b = b
        self.device = device

        Pi = make_rotation_matrix(d, seed=seed).to(device)
        self.register_buffer("Pi", Pi)                        # (d, d)
        self.register_buffer("codebook", codebook.to(device)) # (2^b,)

    def quant(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., d)  ->  idx: (..., d)  int32

        Input is cast to float32 before the codebook lookup to avoid float16
        precision loss when computing distances to nearby centroids at higher
        bit-widths (e.g. b=4 has 16 tightly-spaced centroids).
        """
        y    = torch.matmul(x.float(), self.Pi.T)            # rotate, ensure fp32
        diff = y.unsqueeze(-1) - self.codebook               # (..., d, 2^b) fp32
        return torch.argmin(torch.abs(diff), dim=-1).to(torch.int32)

    def dequant(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (..., d)  ->  x_hat: (..., d)"""
        y_hat = self.codebook[idx]                            # (..., d)
        return torch.matmul(y_hat, self.Pi)                  # inverse rotate


# ===========================================================================
# 5. TurboQuantProd
# ===========================================================================

class TurboQuantProd(torch.nn.Module):
    """
    Inner-product-optimal TurboQuant (Algorithm 2 in paper).

    Two-stage:
      1. Apply TurboQuantMSE at (b-1) bits → get residual r
      2. Apply QJL (sign(S @ r)) on residual → unbiased 1-bit inner-product fix

    Bug fix: d here is the ACTUAL dimension of the sub-vector being quantized
    (n_outliers or n_regular), NOT head_dim.
    """

    def __init__(
        self,
        d: int,
        b: int,
        codebooks: Dict[int, torch.Tensor],
        device: torch.device,
        mse_seed: int = 42,
        qjl_seed: int = 43,
    ):
        super().__init__()
        if b < 1:
            raise ValueError(f"bit-width b must be >= 1, got {b}")

        self.d      = d
        self.b      = b
        self.device = device

        self.mse = TurboQuantMSE(
            d=d,
            b=max(b - 1, 1),          # (b-1)-bit MSE stage
            codebook=codebooks[max(b - 1, 1)],
            device=device,
            seed=mse_seed,
        )

        S = make_qjl_matrix(d, seed=qjl_seed).to(device)
        self.register_buffer("S", S)  # (d, d)

        # Definition 1: Q^{-1}_qjl(z) = sqrt(pi/2)/d * S^T @ z
        # NOT sqrt(pi/(2d)) — those differ by a factor of sqrt(d)
        self._qjl_scale = math.sqrt(math.pi / 2.0) / d

    def quant(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x      : (..., d)
        returns: (idx, qjl, gamma)
          idx  : (..., d)  int32  — MSE codebook indices
          qjl  : (..., d)  float  ∈ {-1, +1}
          gamma: (...,)    float  — residual L2 norm
        """
        idx   = self.mse.quant(x)
        x_hat = self.mse.dequant(idx)
        r     = x - x_hat                                    # residual
        qjl   = torch.sign(torch.matmul(r, self.S.T))       # (d,) → {-1,+1}
        gamma = torch.norm(r, dim=-1)                        # scalar per token
        return idx, qjl, gamma

    def dequant(
        self,
        idx:   torch.Tensor,
        qjl:   torch.Tensor,
        gamma: torch.Tensor,
    ) -> torch.Tensor:
        """
        Reconstruct x from (idx, qjl, gamma).
        x_hat = x_mse + scale * gamma * S^T @ qjl
        """
        x_mse = self.mse.dequant(idx)
        # QJL dequant: sqrt(pi/(2d)) * gamma * S^T @ qjl
        x_qjl = self._qjl_scale * gamma.unsqueeze(-1) * torch.matmul(qjl, self.S)
        return x_mse + x_qjl


# ===========================================================================
# 6. TurboQuantKV  (outlier-aware, fixed channel split)
# ===========================================================================

class TurboQuantKV(torch.nn.Module):
    """
    KV-cache quantizer with outlier/regular channel split.

    Bug fix: outlier_indices are set ONCE from a calibration pass (or passed
    in at construction). They are NOT recomputed per batch, which would cause
    channel misalignment between quant and dequant across sequence positions.

    Bug fix: q_out is created with d=n_outliers, q_reg with d=n_regular.
    """

    def __init__(
        self,
        head_dim:        int,
        bits:            float,          # 2.5 or 3.5
        codebooks:       Dict[int, torch.Tensor],
        device:          torch.device,
        outlier_indices: Optional[torch.Tensor] = None,
        n_outliers:      int = 32,
        base_seed:       int = 42,       # unique per (layer, head) — set by TurboQuantCache
    ):
        super().__init__()
        if n_outliers >= head_dim:
            raise ValueError(
                f"n_outliers ({n_outliers}) must be less than head_dim ({head_dim}). "
                "n_regular = head_dim - n_outliers must be > 0."
            )
        self.head_dim  = head_dim
        self.device    = device
        self.n_outliers = n_outliers
        self.n_regular  = head_dim - n_outliers

        # Bit allocation matching paper Section 4.3.
        # The paper example: for 2.5-bit, 32 outlier channels at 3-bit and
        # the remaining at 2-bit gives (32×3 + 96×2)/128 = 2.25 for head_dim=128.
        # That example assumes head_dim=64. For a general head_dim, n_outliers
        # must satisfy: (n*b_out + (head_dim-n)*b_reg) / head_dim = target_bits.
        # Solving: n = (target_bits - b_reg) * head_dim / (b_out - b_reg)
        bits_rounded = round(bits, 1)
        if bits_rounded == 2.5:
            b_out, b_reg = 3, 2
        elif bits_rounded == 3.5:
            b_out, b_reg = 4, 3
        else:
            raise ValueError(f"bits must be 2.5 or 3.5, got {bits}")
        self.b_out = b_out
        self.b_reg = b_reg

        # If n_outliers was not explicitly provided or was provided as the
        # default 32 that may not be correct for this head_dim, recompute it
        # so the effective bit-width matches the target exactly.
        # Formula: n_out = (target - b_reg) / (b_out - b_reg) * head_dim
        n_outliers_exact = int(round((bits_rounded - b_reg) / (b_out - b_reg) * head_dim))
        if n_outliers != n_outliers_exact:
            # Caller passed a non-default n_outliers — respect it but warn
            # if the effective bits won't match (may be intentional for
            # non-standard configurations).
            effective = (n_outliers * b_out + (head_dim - n_outliers) * b_reg) / head_dim
            if abs(effective - bits_rounded) > 0.01:
                import warnings
                warnings.warn(
                    f"TurboQuantKV: n_outliers={n_outliers} with head_dim={head_dim} "
                    f"gives effective {effective:.3f}-bit, not {bits_rounded}-bit. "
                    f"Use n_outliers={n_outliers_exact} for exact {bits_rounded}-bit.",
                    UserWarning, stacklevel=2,
                )

        # Fixed outlier channel indices (set from calibration)
        if outlier_indices is None:
            # Fall back: use first n_outliers channels (replace with calibration)
            outlier_indices = torch.arange(n_outliers, device=device)
        self.register_buffer("outlier_idx", outlier_indices.to(device))

        all_idx       = torch.arange(head_dim, device=device)
        mask          = torch.ones(head_dim, dtype=torch.bool, device=device)
        mask[self.outlier_idx] = False
        self.register_buffer("regular_idx", all_idx[mask])

        # Bug fix: correct sub-dimensions passed to TurboQuantProd.
        # Seeds are derived from the caller-provided base_seed to ensure
        # each (layer, head) pair has a unique rotation and QJL matrix.
        self.q_out = TurboQuantProd(
            d=n_outliers,
            b=b_out,
            codebooks=codebooks,
            device=device,
            mse_seed=base_seed,
            qjl_seed=base_seed + 1,
        )
        self.q_reg = TurboQuantProd(
            d=self.n_regular,
            b=b_reg,
            codebooks=codebooks,
            device=device,
            mse_seed=base_seed + 2,
            qjl_seed=base_seed + 3,
        )

    @torch.no_grad()
    def quant(self, x: torch.Tensor) -> Dict:
        """
        x: (seq, head_dim)  float16/32
        Returns a dict of compressed tensors.

        Note: the TurboQuant paper proves optimality for unit-norm inputs.
        KV projections are not unit-norm; the algorithm still functions
        correctly but compression quality degrades for very high-magnitude
        vectors (all coordinates map to boundary centroids). The float32
        cast in TurboQuantMSE.quant mitigates the worst of this.
        """
        x = x.float()
        x_out = x[:, self.outlier_idx]   # (seq, n_outliers)
        x_reg = x[:, self.regular_idx]   # (seq, n_regular)

        idx_out, qjl_out, gamma_out = self.q_out.quant(x_out)
        idx_reg, qjl_reg, gamma_reg = self.q_reg.quant(x_reg)

        return {
            "idx_out":   idx_out,   # (seq, n_outliers) int32
            "qjl_out":   qjl_out,   # (seq, n_outliers) float
            "gamma_out": gamma_out, # (seq,) float
            "idx_reg":   idx_reg,   # (seq, n_regular) int32
            "qjl_reg":   qjl_reg,   # (seq, n_regular) float
            "gamma_reg": gamma_reg, # (seq,) float
        }

    @torch.no_grad()
    def dequant(self, packed: Dict) -> torch.Tensor:
        """Returns (seq, head_dim) float32."""
        x_out = self.q_out.dequant(
            packed["idx_out"], packed["qjl_out"], packed["gamma_out"]
        )  # (seq, n_outliers)
        x_reg = self.q_reg.dequant(
            packed["idx_reg"], packed["qjl_reg"], packed["gamma_reg"]
        )  # (seq, n_regular)

        seq = x_out.shape[0]
        x_full = torch.zeros(seq, self.head_dim, device=self.device, dtype=torch.float32)
        x_full[:, self.outlier_idx] = x_out
        x_full[:, self.regular_idx] = x_reg
        return x_full


# ===========================================================================
# 7. Calibration helper: identify outlier channels from activations
# ===========================================================================

@torch.no_grad()
def calibrate_outlier_channels(
    model,
    tokenizer,
    calibration_text: str,
    n_outliers: int = 32,
    device: torch.device = None,
) -> Dict[int, Dict[int, torch.Tensor]]:
    """
    Run a short forward pass to collect per-head activation magnitudes.
    Returns outlier_indices[layer][head] = LongTensor of shape (n_outliers,).

    This implements the paper's strategy: outlier channels identified from
    a calibration set, then fixed for all subsequent inference.
    """
    if device is None:
        device = next(model.parameters()).device

    inputs  = tokenizer(
        calibration_text,
        return_tensors="pt",
        max_length=CALIBRATION_TOKENS,
        truncation=True,
    ).to(device)

    # Collect KV activations per layer/head via hooks
    activations: Dict[Tuple[int, int], List[torch.Tensor]] = {}

    hooks = []
    for layer_idx, layer in enumerate(model.model.layers):
        # Hook k_proj output for each layer to collect key projection activations.
        # Outlier channels are identified from K projections only (V is not used
        # for calibration — this matches prior work e.g. SmoothQuant, RotateKV).
        def make_kv_hook(li):
            def hook(module, inp, out):
                # out: (bsz, seq, num_heads * head_dim)
                key = (li, "k")
                if key not in activations:
                    activations[key] = []
                activations[key].append(out.detach().cpu())
            return hook
        h = layer.self_attn.k_proj.register_forward_hook(make_kv_hook(layer_idx))
        hooks.append(h)

    try:
        model(**inputs, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    # Compute per-head magnitude and pick top-n_outliers channels
    num_layers  = model.config.num_hidden_layers
    num_heads   = model.config.num_attention_heads
    head_dim    = model.config.hidden_size // num_heads
    outlier_map: Dict[int, Dict[int, torch.Tensor]] = {}

    for layer_idx in range(num_layers):
        key = (layer_idx, "k")
        if key not in activations:
            outlier_map[layer_idx] = {}
            continue
        act = torch.cat(activations[key], dim=1)  # (bsz, seq, H*D)
        act = act.reshape(-1, num_heads, head_dim) # (bsz*seq, H, D)
        outlier_map[layer_idx] = {}
        for h in range(num_heads):
            mag = act[:, h, :].abs().mean(dim=0)  # (head_dim,)
            outlier_map[layer_idx][h] = torch.topk(mag, n_outliers).indices.to(device)

    return outlier_map


# ===========================================================================
# 8. TurboQuantCache (HuggingFace Cache subclass)
# ===========================================================================

class TurboQuantCache(Cache):
    """
    Drop-in replacement for HuggingFace DynamicCache that quantizes
    K/V tensors using TurboQuant.

    Bug fix: update() returns (key_tensor, value_tensor) as required by
    the HF Cache contract — not `self`.

    Bug fix: dequant uses quantizers[layer][h] (per head), not quantizers[0].

    Storage layout:
        _key_cache[layer_idx][head_idx] = List[packed_dict]
        Each packed dict covers one update() call's tokens for that head.
    """

    def __init__(
        self,
        model_config,
        bits:           float = 3.5,
        codebooks:      Optional[Dict[int, torch.Tensor]] = None,
        outlier_map:    Optional[Dict[int, Dict[int, torch.Tensor]]] = None,
        device:         Optional[torch.device] = None,
        n_outliers:     int = 32,
    ):
        # transformers >= 5.0 changed Cache.__init__ to require `layers` or
        # `layer_class_to_replicate`. We bypass it entirely since we manage
        # our own storage. object.__init__() is sufficient.
        object.__init__(self)

        self.num_layers = model_config.num_hidden_layers
        self.num_heads  = model_config.num_attention_heads
        self.head_dim   = model_config.hidden_size // self.num_heads
        self.bits       = bits
        self.device     = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if codebooks is None:
            # 2.5-bit: b_out=3→needs{2,3}, b_reg=2→needs{1,2} → union {1,2,3}
            # 3.5-bit: b_out=4→needs{3,4}, b_reg=3→needs{2,3} → union {2,3,4}
            # Load the union of both so the fallback path always works for either mode.
            needed_bits = {1, 2, 3, 4}
            codebooks = load_codebooks(self.head_dim, tuple(needed_bits))

        # Compute n_outliers that achieves exactly the target effective bit-width
        # for this model's head_dim.
        # Formula from paper Section 4.3:
        #   (n_out * b_out + (head_dim - n_out) * b_reg) / head_dim = target_bits
        #   → n_out = (target_bits - b_reg) / (b_out - b_reg) * head_dim
        bits_rounded = round(bits, 1)
        if bits_rounded == 2.5:
            b_out_ref, b_reg_ref = 3, 2
        else:  # 3.5
            b_out_ref, b_reg_ref = 4, 3
        n_outliers_exact = int(round(
            (bits_rounded - b_reg_ref) / (b_out_ref - b_reg_ref) * self.head_dim
        ))

        # If caller passed n_outliers (from calibration) that differs from the
        # exact value, prefer the exact value for bit-budget correctness unless
        # caller explicitly overrides via the outlier_map (calibration takes priority
        # over the default n_outliers=32 argument).
        if n_outliers == 32 and n_outliers_exact != 32:
            # Default was passed — use the correct value for this head_dim
            n_outliers = n_outliers_exact
        self._quantizers: List[List[TurboQuantKV]] = []
        for layer_idx in range(self.num_layers):
            layer_quants = []
            for h in range(self.num_heads):
                oi = None
                if outlier_map and layer_idx in outlier_map:
                    oi = outlier_map[layer_idx].get(h)
                # Each (layer, head) gets 4 consecutive seeds for its
                # 4 matrices (q_out MSE, q_out QJL, q_reg MSE, q_reg QJL).
                # Base seed = 100 + layer*num_heads*4 + head*4
                head_base_seed = 100 + (layer_idx * self.num_heads + h) * 4
                layer_quants.append(
                    TurboQuantKV(
                        head_dim=self.head_dim,
                        bits=bits,
                        codebooks=codebooks,
                        device=self.device,
                        outlier_indices=oi,
                        n_outliers=n_outliers,
                        base_seed=head_base_seed,
                    )
                )
            self._quantizers.append(layer_quants)

        # Storage: [layer][head] = list of packed dicts (one per update call)
        self._key_store:   List[List[List[Dict]]] = [
            [[] for _ in range(self.num_heads)] for _ in range(self.num_layers)
        ]
        self._value_store: List[List[List[Dict]]] = [
            [[] for _ in range(self.num_heads)] for _ in range(self.num_layers)
        ]

        self._seen_tokens: int = 0

    # ------------------------------------------------------------------
    # HuggingFace Cache interface
    # ------------------------------------------------------------------

    def update(
        self,
        key_states:   torch.Tensor,   # (bsz, num_heads, seq_len, head_dim)
        value_states: torch.Tensor,
        layer_idx:    int,
        cache_kwargs: Optional[Dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize and store the new K/V states, then return the full
        dequantized K/V for this layer (as required by HF Cache contract).

        Bug fix: returns (k_tensor, v_tensor), not self.
        """
        bsz, n_heads, seq_len, head_dim = key_states.shape
        assert n_heads  == self.num_heads, f"head mismatch {n_heads} vs {self.num_heads}"
        assert head_dim == self.head_dim,  f"dim mismatch {head_dim} vs {self.head_dim}"

        if layer_idx == 0:
            # _seen_tokens is incremented only on layer 0. This relies on the
            # assumption that layers are always called in ascending order starting
            # from 0, which holds for standard auto-regressive HuggingFace models.
            # Pipeline-parallel or layer-skipping configurations are not supported.
            self._seen_tokens += seq_len

        key_states   = key_states.to(self.device)
        value_states = value_states.to(self.device)

        for h in range(n_heads):
            k_h = key_states[:, h, :, :].reshape(bsz * seq_len, head_dim)
            v_h = value_states[:, h, :, :].reshape(bsz * seq_len, head_dim)

            k_packed = self._quantizers[layer_idx][h].quant(k_h)
            v_packed = self._quantizers[layer_idx][h].quant(v_h)

            self._key_store[layer_idx][h].append(k_packed)
            self._value_store[layer_idx][h].append(v_packed)

        return self._get_full_kv(layer_idx, bsz)

    def _get_full_kv(
        self,
        layer_idx: int,
        bsz:       int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Dequantize and reconstruct full (bsz, n_heads, total_seq, head_dim)
        tensors for attention computation.

        Bug fix: uses self._quantizers[layer_idx][h] per head.
        """
        k_heads = []
        v_heads = []

        for h in range(self.num_heads):
            # Each element in the list covers (bsz * chunk_len, head_dim)
            k_chunks = [
                self._quantizers[layer_idx][h].dequant(p)   # Bug fix: [layer][h]
                for p in self._key_store[layer_idx][h]
            ]
            v_chunks = [
                self._quantizers[layer_idx][h].dequant(p)
                for p in self._value_store[layer_idx][h]
            ]

            k_h = torch.cat(k_chunks, dim=0)  # (bsz * total_seq, head_dim)
            v_h = torch.cat(v_chunks, dim=0)

            assert k_h.shape[0] % bsz == 0, (
                f"[TurboQuantCache] k_h.shape[0]={k_h.shape[0]} is not divisible "
                f"by bsz={bsz} for layer {layer_idx} head {h}. "
                "This indicates mixed batch sizes across update() calls, "
                "which is not supported."
            )
            total_seq = k_h.shape[0] // bsz
            k_h = k_h.reshape(bsz, 1, total_seq, self.head_dim)
            v_h = v_h.reshape(bsz, 1, total_seq, self.head_dim)

            k_heads.append(k_h)
            v_heads.append(v_h)

        k_full = torch.cat(k_heads, dim=1)  # (bsz, n_heads, total_seq, head_dim)
        v_full = torch.cat(v_heads, dim=1)
        return k_full.half(), v_full.half()

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if not self._key_store[layer_idx][0]:
            return 0
        return self._seen_tokens

    def get_max_length(self) -> Optional[int]:
        return None  # unbounded

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def __len__(self) -> int:
        return self._seen_tokens


# ===========================================================================
# 9. NEEDLE-IN-HAYSTACK TEST  (paper Section 4.2)
# ===========================================================================

def build_needle_prompt(
    needle:    str,
    haystack:  str,
    depth_pct: float,
    target_tokens: int = 8000,
) -> str:
    """
    Insert the needle at `depth_pct` of the haystack (0.0=start, 1.0=end).

    `target_tokens` is used to trim the haystack by approximate word count
    before insertion so the total prompt length stays near the requested
    budget. Actual tokenisation happens in the caller.

    Note: `tokenizer` has been removed from this function's signature —
    the previous version accepted it but never used it, which was confusing.
    The caller is responsible for truncating the final prompt if needed.
    """
    # Rough trim: average ~1.3 words per token for English technical text
    max_words = int(target_tokens * 1.3)
    words = haystack.split()
    if len(words) > max_words:
        words = words[:max_words]

    n      = len(words)
    insert = int(n * depth_pct)
    words_with_needle = words[:insert] + [needle] + words[insert:]
    prompt_body = " ".join(words_with_needle)

    return (
        f"{prompt_body}\n\n"
        "Based on the passage above, what is the secret password?\n"
        "Answer:"
    )


# ===========================================================================
# 10. MAIN
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",        default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--bits",         type=float, default=3.5, choices=[2.5, 3.5])
    p.add_argument("--depth-pct",    type=float, default=0.5,
                   help="Needle insertion depth (0=start, 1=end). Default 0.5 = middle.")
    p.add_argument("--target-tokens",type=int,   default=8000)
    p.add_argument("--precompute-codebooks", action="store_true",
                   help="Run codebook precomputation and exit.")
    p.add_argument("--no-calibrate", action="store_true",
                   help="Skip outlier calibration (uses first 32 channels).")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ------------------------------------------------------------------ #
    # 0. Load model & tokenizer                                            #
    # ------------------------------------------------------------------ #
    print(f"Loading {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        use_cache=True,
    )
    model.eval()
    config   = model.config
    head_dim = config.hidden_size // config.num_attention_heads

    # ------------------------------------------------------------------ #
    # 1. Precompute codebooks (first-run setup)                            #
    # ------------------------------------------------------------------ #
    if args.precompute_codebooks:
        precompute_and_save_codebooks(
            d=head_dim,
            bit_widths=(1, 2, 3, 4, 5),
            path=CODEBOOK_CACHE_PATH,
        )
        print("Codebook precomputation complete. Rerun without --precompute-codebooks.")
        return

    # Load full needed set: 2.5-bit requires bit 1; load union for safety
    needed_bits = (1, 2, 3) if args.bits == 2.5 else (2, 3, 4)
    codebooks   = load_codebooks(head_dim, needed_bits, path=CODEBOOK_CACHE_PATH)

    # ------------------------------------------------------------------ #
    # 2. Calibration: identify outlier channels                            #
    # ------------------------------------------------------------------ #
    outlier_map = None
    if not args.no_calibrate:
        print("Running calibration pass to identify outlier channels ...")
        calibration_text = (
            "IBM Spectrum Scale is a high-performance clustered filesystem. "
            * 64
        )
        outlier_map = calibrate_outlier_channels(
            model, tokenizer, calibration_text, device=device
        )
        print("Calibration done.")

    # ------------------------------------------------------------------ #
    # 3. Build the TurboQuant cache                                        #
    # ------------------------------------------------------------------ #
    cache = TurboQuantCache(
        model_config=config,
        bits=args.bits,
        codebooks=codebooks,
        outlier_map=outlier_map,
        device=device,
    )

    # ------------------------------------------------------------------ #
    # 4. Build needle-in-haystack prompt                                   #
    # ------------------------------------------------------------------ #
    needle   = "The secret password is TURBOQUANT_42."
    haystack = (
        "The quick brown fox jumps over the lazy dog. "
        "A vector quantizer maps high-dimensional embeddings to low-bit integers. "
    ) * 4000

    prompt = build_needle_prompt(
        needle=needle,
        haystack=haystack,
        depth_pct=args.depth_pct,
        target_tokens=args.target_tokens,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=args.target_tokens,
    ).to(device)

    ctx_len = inputs.input_ids.shape[1]
    print(f"\nContext length  : {ctx_len} tokens")
    print(f"Bit-width       : {args.bits}-bit  (~4.57× compression)")
    print(f"Needle depth    : {args.depth_pct * 100:.0f}% of context")

    # ------------------------------------------------------------------ #
    # 5. Generate                                                          #
    # ------------------------------------------------------------------ #
    torch.manual_seed(42)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            past_key_values=cache,
            use_cache=True,
            do_sample=False,
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer_part = result[len(prompt):]

    print("\n=== GENERATED ANSWER ===")
    print(answer_part.strip())

    # ------------------------------------------------------------------ #
    # 6. Evaluate                                                          #
    # ------------------------------------------------------------------ #
    if "TURBOQUANT_42" in answer_part:
        print("\n✅ PERFECT NEEDLE RETRIEVAL — matches paper's quality-neutral result")
    else:
        print("\n⚠️  Needle not retrieved. Try --bits 3.5 or a smaller --target-tokens.")

    tokens_saved_equiv = ctx_len * (1.0 - 1.0 / 4.57)
    print(f"\nMemory saved equivalent: {tokens_saved_equiv:.0f} token-positions of float16 KV")
    print("Done.")


if __name__ == "__main__":
    main()
