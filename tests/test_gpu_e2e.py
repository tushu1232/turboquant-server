"""
tests/test_gpu_e2e.py
=====================
End-to-end tests that require CUDA GPU and model weights.
All tests auto-skip when CUDA is unavailable.

Run with:
    pytest tests/test_gpu_e2e.py -m gpu -v

Set TEST_MODEL env var to use a smaller model for faster iteration:
    TEST_MODEL=meta-llama/Llama-3.1-8B-Instruct pytest tests/test_gpu_e2e.py -m gpu
"""

import os
import math
import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.slow,
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA GPU required for GPU end-to-end tests",
    ),
]

TEST_MODEL = os.getenv("TEST_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
DEVICE     = torch.device("cuda")


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(scope="module")
def model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"\nLoading {TEST_MODEL} on GPU …")
    tokenizer = AutoTokenizer.from_pretrained(TEST_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        TEST_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        use_cache=True,
    )
    model.eval()
    return model, tokenizer


@pytest.fixture(scope="module")
def gpu_codebooks(model_and_tokenizer):
    model, _ = model_and_tokenizer
    from turboquant_corrected import load_codebooks
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    return load_codebooks(head_dim, (1, 2, 3, 4))


@pytest.fixture(scope="module")
def gpu_cache_35(model_and_tokenizer, gpu_codebooks):
    model, _ = model_and_tokenizer
    from turboquant_corrected import TurboQuantCache
    return TurboQuantCache(
        model_config=model.config,
        bits=3.5,
        codebooks=gpu_codebooks,
        device=DEVICE,
    )


# ===========================================================================
# Cache GPU correctness
# ===========================================================================

class TestCacheGPU:

    def test_update_runs_on_gpu(self, model_and_tokenizer, gpu_codebooks):
        """TurboQuantCache.update() must execute without error on GPU tensors."""
        from turboquant_corrected import TurboQuantCache
        model, _ = model_and_tokenizer
        cache = TurboQuantCache(
            model_config=model.config,
            bits=3.5,
            codebooks=gpu_codebooks,
            device=DEVICE,
        )
        bsz      = 1
        n_heads  = model.config.num_attention_heads
        head_dim = model.config.hidden_size // n_heads
        k = torch.randn(bsz, n_heads, 8, head_dim, device=DEVICE)
        v = torch.randn(bsz, n_heads, 8, head_dim, device=DEVICE)
        k_out, v_out = cache.update(k, v, layer_idx=0)
        assert k_out.shape == (bsz, n_heads, 8, head_dim)
        assert k_out.device.type == "cuda"

    def test_cache_reduces_memory_vs_full_precision(self, model_and_tokenizer, gpu_codebooks):
        """
        KV cache at 3.5-bit should use meaningfully less GPU memory than float16.
        Compare peak memory for a forward pass with and without compression.
        """
        from turboquant_corrected import TurboQuantCache
        from transformers import DynamicCache
        model, tokenizer = model_and_tokenizer

        text   = "IBM Spectrum Scale is a parallel distributed filesystem. " * 50
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)

        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=10, use_cache=True)
        mem_full = torch.cuda.max_memory_allocated() / 1e9

        head_dim = model.config.hidden_size // model.config.num_attention_heads
        codebooks = load_codebooks(head_dim, (2, 3, 4))
        cache = TurboQuantCache(model_config=model.config, bits=3.5,
                                codebooks=codebooks, device=DEVICE)

        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=10,
                               past_key_values=cache, use_cache=True)
        mem_quant = torch.cuda.max_memory_allocated() / 1e9

        # Quantised path should use at most 90% of full-precision memory
        # (exact ratio depends on model size and sequence length)
        assert mem_quant <= mem_full * 0.9, \
            f"No memory saving: quant={mem_quant:.2f}GB vs full={mem_full:.2f}GB"


# ===========================================================================
# Needle-in-haystack
# ===========================================================================

class TestNeedleInHaystack:

    @pytest.mark.parametrize("bits,depth_pct", [
        (3.5, 0.5),
        (3.5, 0.0),
        (3.5, 1.0),
        (2.5, 0.5),
    ])
    def test_needle_retrieval(self, bits, depth_pct, model_and_tokenizer, gpu_codebooks):
        """
        Paper Section 4.2: at 3.5-bit, needle retrieval should match full precision.
        We test at 8k context (smaller than paper's 104k for CI speed).
        """
        from turboquant_corrected import TurboQuantCache, build_needle_prompt

        model, tokenizer = model_and_tokenizer
        needle   = "The secret GPFS cluster UUID is EVIOX-TQ-TEST-42."
        haystack = (
            "IBM Spectrum Scale GPFS event log. "
            "File system gpfs0 mounted. InfiniBand healthy. "
        ) * 300

        prompt = build_needle_prompt(needle, haystack, depth_pct, target_tokens=8000)
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=8000
        ).to(DEVICE)

        cache = TurboQuantCache(
            model_config=model.config,
            bits=bits,
            codebooks=gpu_codebooks,
            device=DEVICE,
        )

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=40,
                past_key_values=cache,
                use_cache=True,
                do_sample=False,
            )

        answer = tokenizer.decode(output[0, inputs.input_ids.shape[1]:],
                                  skip_special_tokens=True)
        assert "EVIOX-TQ-TEST-42" in answer, \
            f"bits={bits} depth={depth_pct}: needle not found in '{answer[:100]}'"


# ===========================================================================
# Distortion on real model activations
# ===========================================================================

class TestDistortionOnActivations:

    def test_mse_distortion_within_bound_on_kv(self, model_and_tokenizer, gpu_codebooks):
        """
        Theorem 1: D_mse <= sqrt(3pi)/2 * 4^{-b} for unit-norm inputs.
        KV projections are not unit-norm, but after normalisation the bound
        should approximately hold.
        """
        from turboquant_corrected import TurboQuantMSE
        model, tokenizer = model_and_tokenizer
        head_dim = model.config.hidden_size // model.config.num_attention_heads

        # Collect real K activations via hook
        activations = []
        def hook(module, inp, out):
            activations.append(out.detach())

        layer = model.model.layers[0]
        h = layer.self_attn.k_proj.register_forward_hook(hook)

        text   = "IBM Spectrum Scale GPFS. " * 20
        inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            model(**inputs, use_cache=False)
        h.remove()

        act = activations[0].reshape(-1, head_dim).float()
        norms = act.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        act_norm = act / norms  # normalise for theorem applicability

        mse_mod = TurboQuantMSE(
            d=head_dim, b=3, codebook=gpu_codebooks[3], device=DEVICE
        )
        x_hat = mse_mod.dequant(mse_mod.quant(act_norm))
        total_mse = ((act_norm - x_hat) ** 2).sum(dim=-1).mean().item()

        upper = math.sqrt(3 * math.pi) / 2 * (4 ** -3)
        assert total_mse <= upper * 2.0, \
            f"D_mse={total_mse:.5f} > 2 * paper_bound={upper:.5f}"

    def test_unbiasedness_on_real_kv(self, model_and_tokenizer, gpu_codebooks):
        """
        Theorem 2: inner product estimator should be approximately unbiased
        on real KV activations.
        """
        from turboquant_corrected import TurboQuantProd
        model, tokenizer = model_and_tokenizer
        head_dim = model.config.hidden_size // model.config.num_attention_heads

        activations = []
        def hook(module, inp, out):
            activations.append(out.detach())

        h = model.model.layers[0].self_attn.k_proj.register_forward_hook(hook)
        text   = "IBM Spectrum Scale. " * 10
        inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            model(**inputs, use_cache=False)
        h.remove()

        act  = activations[0].reshape(-1, head_dim).float()
        norms = act.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        act_norm = act / norms
        queries = torch.randn_like(act_norm)

        prod = TurboQuantProd(d=head_dim, b=4, codebooks=gpu_codebooks, device=DEVICE)
        true_ips = (act_norm * queries).sum(dim=-1)
        idx, qjl, gamma = prod.quant(act_norm)
        est_ips = (queries * prod.dequant(idx, qjl, gamma)).sum(dim=-1)

        bias = (est_ips - true_ips).abs().mean().item()
        assert bias < 0.3, f"mean absolute bias on real KV: {bias:.4f}"


# ===========================================================================
# Engine integration
# ===========================================================================

class TestEngineGPU:

    @pytest.fixture(scope="class")
    def engine(self, model_and_tokenizer):
        from app.config import ServerConfig
        from app.engine import TurboQuantEngine
        cfg = ServerConfig(
            model_name=TEST_MODEL,
            default_bits=3.5,
            device_map="auto",
            max_new_tokens=50,
            max_context_length=4096,
        )
        eng = TurboQuantEngine(cfg)
        # Directly assign loaded model/tokenizer to avoid double-loading
        model, tokenizer = model_and_tokenizer
        eng.model     = model
        eng.tokenizer = tokenizer
        eng._ensure_codebooks()
        eng.is_ready = True
        return eng

    def test_generate_returns_dict(self, engine):
        result = engine.generate("What is GPFS?", max_new_tokens=10)
        assert "text" in result
        assert "prompt_tokens" in result
        assert "completion_tokens" in result

    def test_generate_text_non_empty(self, engine):
        result = engine.generate("GPFS stands for", max_new_tokens=10)
        assert len(result["text"].strip()) > 0

    def test_generate_prompt_tokens_positive(self, engine):
        result = engine.generate("Hello world", max_new_tokens=5)
        assert result["prompt_tokens"] > 0

    def test_generate_35bit(self, engine):
        result = engine.generate("GPFS is", max_new_tokens=10, bits=3.5)
        assert result["text"]

    def test_generate_25bit(self, engine):
        result = engine.generate("GPFS is", max_new_tokens=10, bits=2.5)
        assert result["text"]

    def test_generate_stream_yields_tokens(self, engine):
        tokens = list(engine.generate_stream(
            "IBM Spectrum Scale", max_new_tokens=10, bits=3.5
        ))
        assert len(tokens) > 0
        assert all(isinstance(t, str) for t in tokens)

    def test_generate_stream_text_non_empty(self, engine):
        tokens = list(engine.generate_stream(
            "GPFS is a", max_new_tokens=10
        ))
        assert "".join(tokens).strip()
