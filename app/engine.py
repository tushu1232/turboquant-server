"""
TurboQuantEngine
================
Wraps model loading, calibration, codebook management, and generation.
Separates all ML concerns from the HTTP layer in server.py.
"""

import gc
import logging
import os
import time
from threading import Lock
from typing import Dict, Iterator, List, Optional, Union

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer,
    StoppingCriteria,
    StoppingCriteriaList,
)
from threading import Thread

# TurboQuant core (from corrected implementation)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from turboquant_corrected import (
    TurboQuantCache,
    precompute_and_save_codebooks,
    load_codebooks,
    calibrate_outlier_channels,
)
from app.config import ServerConfig

log = logging.getLogger("turboquant.engine")


# ---------------------------------------------------------------------------
# Stopping criteria for custom stop sequences
# ---------------------------------------------------------------------------

class StopOnSequences(StoppingCriteria):
    def __init__(self, stop_ids: List[List[int]]):
        self.stop_ids = stop_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        """
        Returns True if ALL sequences in the batch have hit a stop sequence.
        Checks every batch index — the original only checked index 0, silently
        ignoring stop sequences in sequences 1..N for bsz > 1.
        """
        for batch_idx in range(input_ids.shape[0]):
            for seq in self.stop_ids:
                if input_ids[batch_idx, -len(seq):].tolist() == seq:
                    # This batch element has hit a stop — check next
                    break
            else:
                # This batch element has not hit any stop sequence yet
                return False
        return True


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class TurboQuantEngine:
    """
    Lifecycle:
      1. __init__  — store config
      2. await load() — download/load model, run calibration, build codebooks
      3. generate() / generate_stream() — thread-safe inference
    """

    def __init__(self, config: ServerConfig):
        self.config    = config
        self.model     = None
        self.tokenizer = None
        self.is_ready  = False
        self._lock     = Lock()

        # Calibration results — outlier channels per (layer, head)
        self._outlier_map: Optional[Dict] = None

        # Codebooks keyed by bit-width
        self._codebooks_35: Optional[Dict] = None
        self._codebooks_25: Optional[Dict] = None

        self._dtype = (
            torch.bfloat16 if config.model_dtype == "bfloat16" else torch.float16
        )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    async def load(self):
        """Load model, tokenizer, codebooks, calibration. Run once at startup."""
        import asyncio
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_sync)

    def _load_sync(self):
        t0 = time.time()

        # 1. Tokenizer
        log.info(f"Loading tokenizer for {self.config.model_name} …")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            use_fast=True,
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # 2. Model
        log.info(f"Loading model ({self.config.model_dtype}, device_map={self.config.device_map}) …")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=self._dtype,
            device_map=self.config.device_map,
            use_cache=True,
        )
        self.model.eval()
        log.info(f"Model loaded in {time.time()-t0:.1f}s")

        # 3. Codebooks
        self._ensure_codebooks()

        # 4. Calibration
        self._run_calibration()

        self.is_ready = True
        log.info("Engine ready.")

    def _ensure_codebooks(self):
        """
        Load or compute Lloyd-Max codebooks, cache to disk.

        Bit-width requirements per mode:
          3.5-bit: b_out=4 → MSE stage b-1=3; b_reg=3 → MSE stage b-1=2. Needs {2,3,4}.
          2.5-bit: b_out=3 → MSE stage b-1=2; b_reg=2 → MSE stage b-1=1. Needs {1,2,3}.
          Load the union {1,2,3,4} so both modes are always covered.
        """
        cfg      = self.config
        head_dim = self.model.config.hidden_size // self.model.config.num_attention_heads

        needed = {1, 2, 3, 4}
        log.info(f"Loading codebooks (head_dim={head_dim}, bit-widths={sorted(needed)}) …")
        codebooks = load_codebooks(head_dim, tuple(needed), path=cfg.codebook_path)

        # 3.5-bit: b_out=4 needs {3,4}; b_reg=3 needs {2,3} → union {2,3,4}
        self._codebooks_35 = {b: codebooks[b] for b in (2, 3, 4)}
        # 2.5-bit: b_out=3 needs {2,3}; b_reg=2 needs {1,2} → union {1,2,3}
        self._codebooks_25 = {b: codebooks[b] for b in (1, 2, 3)}
        log.info("Codebooks ready.")

    def _run_calibration(self):
        """Identify outlier channels from a short calibration pass."""
        log.info("Running calibration pass …")
        calibration_text = (
            "IBM Spectrum Scale GPFS cluster event log: filesystem mount successful. "
            "InfiniBand fabric healthy. Stripe width 16. IO throughput 12 GB/s. "
        ) * 32

        try:
            self._outlier_map = calibrate_outlier_channels(
                model=self.model,
                tokenizer=self.tokenizer,
                calibration_text=calibration_text,
                n_outliers=self.config.n_outliers,
            )
            log.info("Calibration done — outlier channels fixed.")
        except Exception as e:
            log.warning(f"Calibration failed ({e}), falling back to first-N channels.")
            self._outlier_map = None

    # ------------------------------------------------------------------
    # Cache factory
    # ------------------------------------------------------------------

    def _make_cache(self, bits: float) -> TurboQuantCache:
        # Round before comparison — guards against any float imprecision in
        # the bits value reaching this point (e.g. 3.4999999 from a caller).
        codebooks = self._codebooks_35 if round(bits, 1) == 3.5 else self._codebooks_25
        device    = next(self.model.parameters()).device

        return TurboQuantCache(
            model_config=self.model.config,
            bits=bits,
            codebooks=codebooks,
            outlier_map=self._outlier_map,
            device=device,
            n_outliers=self.config.n_outliers,
        )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _build_stopping_criteria(
        self,
        stop: Optional[Union[str, List[str]]],
    ) -> Optional[StoppingCriteriaList]:
        if not stop:
            return None
        stops = [stop] if isinstance(stop, str) else stop
        stop_ids = [
            self.tokenizer.encode(s, add_special_tokens=False)
            for s in stops
        ]
        stop_ids = [s for s in stop_ids if s]
        if not stop_ids:
            return None
        return StoppingCriteriaList([StopOnSequences(stop_ids)])

    def generate(
        self,
        prompt:         str,
        max_new_tokens: int   = 512,
        temperature:    float = 0.0,
        top_p:          float = 1.0,
        bits:           float = 3.5,
        stop:           Optional[Union[str, List[str]]] = None,
    ) -> Dict:
        """
        Blocking generation. Returns dict with text, prompt_tokens,
        completion_tokens.
        Thread-safe via lock — prevents OOM from concurrent large contexts.
        """
        with self._lock:
            return self._generate_inner(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                bits=bits,
                stop=stop,
            )

    def _generate_inner(
        self,
        prompt:         str,
        max_new_tokens: int,
        temperature:    float,
        top_p:          float,
        bits:           float,
        stop:           Optional[Union[str, List[str]]],
    ) -> Dict:
        device = next(self.model.parameters()).device

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_context_length,
        ).to(device)

        prompt_tokens = inputs.input_ids.shape[1]

        cache    = self._make_cache(bits)
        stopping = self._build_stopping_criteria(stop)

        gen_kwargs = dict(
            **inputs,
            past_key_values   = cache,
            use_cache         = True,
            max_new_tokens    = min(max_new_tokens, self.config.max_new_tokens),
            do_sample         = temperature > 0.0,
            temperature       = temperature if temperature > 0.0 else None,
            top_p             = top_p if temperature > 0.0 else None,
            pad_token_id      = self.tokenizer.eos_token_id,
        )
        if stopping:
            gen_kwargs["stopping_criteria"] = stopping

        with torch.no_grad():
            output_ids = self.model.generate(**gen_kwargs)

        # Decode only new tokens
        new_ids           = output_ids[0, prompt_tokens:]
        text              = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        completion_tokens = len(new_ids)

        # Free cache immediately to release GPU memory
        del cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "text":              text,
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    def generate_stream(
        self,
        prompt:         str,
        max_new_tokens: int   = 512,
        temperature:    float = 0.0,
        top_p:          float = 1.0,
        bits:           float = 3.5,
        stop:           Optional[Union[str, List[str]]] = None,
    ) -> Iterator[str]:
        """
        Streaming generation. Yields token strings as they are produced.
        Uses HuggingFace TextIteratorStreamer.

        LOCKING NOTE: self._lock is held for the entire duration of the stream
        (same as generate()). This means:
        - All other inference requests queue behind an active stream.
        - A 130k-token streaming response will block all other requests for
          the full generation time (potentially minutes on large models).
        - This is intentional: concurrent model.generate() calls cause OOM
          on single-GPU deployments. Horizontal scaling is the correct path
          for concurrent-streaming workloads.

        EXECUTOR NOTE: _stream_chat in server.py calls this method from a
        daemon Thread, not the asyncio executor pool. This avoids a potential
        deadlock where the executor is saturated with requests waiting for the
        lock while the asyncio loop cannot drain the SSE queue.
        """
        with self._lock:
            yield from self._generate_stream_inner(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                bits=bits,
                stop=stop,
            )

    def _generate_stream_inner(
        self,
        prompt:         str,
        max_new_tokens: int,
        temperature:    float,
        top_p:          float,
        bits:           float,
        stop:           Optional[Union[str, List[str]]],
    ) -> Iterator[str]:
        device = next(self.model.parameters()).device

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_context_length,
        ).to(device)

        cache    = self._make_cache(bits)
        stopping = self._build_stopping_criteria(stop)
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        gen_kwargs = dict(
            **inputs,
            past_key_values = cache,
            use_cache       = True,
            max_new_tokens  = min(max_new_tokens, self.config.max_new_tokens),
            do_sample       = temperature > 0.0,
            temperature     = temperature if temperature > 0.0 else None,
            top_p           = top_p if temperature > 0.0 else None,
            streamer        = streamer,
            pad_token_id    = self.tokenizer.eos_token_id,
        )
        if stopping:
            gen_kwargs["stopping_criteria"] = stopping

        def _run():
            with torch.no_grad():
                self.model.generate(**gen_kwargs)
            del cache
            gc.collect()

        Thread(target=_run, daemon=True).start()
        yield from streamer
