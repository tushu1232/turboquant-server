"""
tests/test_engine_utils.py
===========================
Unit tests for engine and server utility functions:
  - StopOnSequences
  - _resolve_bits
  - _make_chat_response
  - _build_benchmark_prompt
  - build_needle_prompt
  - ServerConfig
"""

import sys
import os
import math
import time
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "app"))

from app.engine import StopOnSequences
from app.config import ServerConfig
from turboquant_corrected import build_needle_prompt


# ===========================================================================
# StopOnSequences
# ===========================================================================

class TestStopOnSequences:

    def test_single_sequence_match(self):
        s = StopOnSequences([[1, 2, 3]])
        ids = torch.tensor([[10, 20, 1, 2, 3]])
        assert s(ids, None) is True

    def test_single_sequence_no_match(self):
        s = StopOnSequences([[1, 2, 3]])
        ids = torch.tensor([[10, 20, 1, 2, 4]])
        assert s(ids, None) is False

    def test_multi_stop_any_matches(self):
        """Any one stop sequence matching should trigger stop."""
        s = StopOnSequences([[1, 2], [9, 9]])
        ids = torch.tensor([[0, 9, 9]])
        assert s(ids, None) is True

    def test_batch_all_must_match(self):
        """All batch elements must hit a stop sequence to return True."""
        s = StopOnSequences([[5, 6]])
        ids = torch.tensor([[0, 5, 6], [0, 0, 0]])  # only index 0 matches
        assert s(ids, None) is False

    def test_batch_all_match(self):
        s = StopOnSequences([[5, 6]])
        ids = torch.tensor([[0, 5, 6], [9, 5, 6]])
        assert s(ids, None) is True

    def test_empty_batch_vacuously_true(self):
        """Empty batch: no running sequences → stop."""
        s = StopOnSequences([[1, 2]])
        ids = torch.zeros(0, 4, dtype=torch.long)
        assert s(ids, None) is True

    def test_single_token_stop(self):
        s = StopOnSequences([[99]])
        assert s(torch.tensor([[0, 1, 99]]), None) is True
        assert s(torch.tensor([[0, 1, 98]]), None) is False

    def test_stop_longer_than_sequence(self):
        """Stop sequence longer than generated tokens should not match."""
        s = StopOnSequences([[1, 2, 3, 4, 5]])
        ids = torch.tensor([[1, 2, 3]])  # only 3 tokens
        # The slice [-5:] gives all 3 tokens, won't match [1,2,3,4,5]
        assert s(ids, None) is False

    def test_multiple_stops_batch(self):
        """Different batch elements can hit different stop sequences."""
        s = StopOnSequences([[1, 2], [3, 4]])
        ids = torch.tensor([
            [0, 1, 2],   # matches [1,2]
            [0, 3, 4],   # matches [3,4]
        ])
        assert s(ids, None) is True


# ===========================================================================
# _resolve_bits  (tested via the HTTPException import)
# ===========================================================================

class TestResolveBits:

    def setup_method(self):
        """Patch the global config so _resolve_bits can run."""
        import app.server as srv
        from unittest.mock import MagicMock
        self._orig_config = srv.config
        mock_cfg = MagicMock()
        mock_cfg.default_bits = 3.5
        srv.config = mock_cfg
        from app.server import _resolve_bits
        self._resolve = _resolve_bits

    def teardown_method(self):
        import app.server as srv
        srv.config = self._orig_config

    def test_none_returns_default(self):
        assert self._resolve(None) == 3.5

    def test_35_accepted(self):
        assert self._resolve(3.5) == 3.5

    def test_25_accepted(self):
        assert self._resolve(2.5) == 2.5

    def test_float_tolerance_35(self):
        assert self._resolve(3.4999999) == 3.5

    def test_float_tolerance_25(self):
        assert self._resolve(2.5000001) == 2.5

    def test_invalid_raises_400(self):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            self._resolve(4.0)
        assert exc_info.value.status_code == 400

    def test_invalid_message_mentions_value(self):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            self._resolve(1.5)
        assert "1.5" in str(exc_info.value.detail)


# ===========================================================================
# _make_chat_response
# ===========================================================================

class TestMakeChatResponse:

    def setup_method(self):
        import app.server as srv
        from unittest.mock import MagicMock
        self._orig = srv.config
        srv.config = MagicMock()
        srv.config.default_bits = 3.5
        from app.server import _make_chat_response
        self._make = _make_chat_response

    def teardown_method(self):
        import app.server as srv
        srv.config = self._orig

    def test_structure(self):
        r = self._make("abc", "model-x", "hello", 10, 5, bits=3.5)
        assert "id" in r and "choices" in r and "usage" in r and "x_turboquant" in r

    def test_x_turboquant_reflects_actual_bits_35(self):
        r = self._make("abc", "model-x", "hello", 10, 5, bits=3.5)
        assert r["x_turboquant"]["kv_bits"] == 3.5

    def test_x_turboquant_reflects_actual_bits_25(self):
        """When request used 2.5-bit, response must report 2.5, not the default 3.5."""
        r = self._make("abc", "model-x", "hello", 10, 5, bits=2.5)
        assert r["x_turboquant"]["kv_bits"] == 2.5

    def test_compression_ratio_matches_bits(self):
        from app.server import COMPRESSION_RATIOS
        r25 = self._make("a", "m", "t", 1, 1, bits=2.5)
        r35 = self._make("a", "m", "t", 1, 1, bits=3.5)
        assert r25["x_turboquant"]["kv_compression_ratio"] == COMPRESSION_RATIOS[2.5]
        assert r35["x_turboquant"]["kv_compression_ratio"] == COMPRESSION_RATIOS[3.5]

    def test_usage_totals_correct(self):
        r = self._make("a", "m", "t", prompt_tokens=10, completion_tokens=5, bits=3.5)
        assert r["usage"]["total_tokens"] == 15

    def test_created_is_recent_timestamp(self):
        r = self._make("a", "m", "t", 1, 1, bits=3.5)
        assert abs(r["created"] - int(time.time())) < 5

    def test_model_name_preserved(self):
        r = self._make("a", "my-custom-model", "hi", 1, 1, bits=3.5)
        assert r["model"] == "my-custom-model"

    def test_content_preserved(self):
        r = self._make("a", "m", "This is the answer.", 1, 1, bits=3.5)
        assert r["choices"][0]["message"]["content"] == "This is the answer."

    def test_finish_reason_default_stop(self):
        r = self._make("a", "m", "hi", 1, 1, bits=3.5)
        assert r["choices"][0]["finish_reason"] == "stop"

    def test_finish_reason_custom(self):
        r = self._make("a", "m", "hi", 1, 1, bits=3.5, finish_reason="length")
        assert r["choices"][0]["finish_reason"] == "length"


# ===========================================================================
# _build_benchmark_prompt
# ===========================================================================

class TestBuildBenchmarkPrompt:

    @pytest.fixture(autouse=True)
    def import_fn(self):
        from app.server import _build_benchmark_prompt
        self.build = _build_benchmark_prompt

    @pytest.mark.parametrize("task", ["needle", "summarize", "qa"])
    def test_returns_string(self, task):
        assert isinstance(self.build(task, 512), str)

    @pytest.mark.parametrize("task", ["needle", "summarize", "qa"])
    def test_max_reps_cap_large_tokens(self, task):
        """For target_tokens=131072, output must be < 500KB (MAX_REPS cap)."""
        prompt = self.build(task, 131_072)
        assert len(prompt) < 500_000, f"{task}: {len(prompt)} chars"

    def test_needle_task_contains_uuid(self):
        prompt = self.build("needle", 512)
        assert "EV10X-ABCD-9912" in prompt

    def test_needle_task_contains_question(self):
        prompt = self.build("needle", 512)
        assert "GPFS cluster UUID" in prompt

    def test_summarize_task_contains_instruction(self):
        prompt = self.build("summarize", 512)
        assert "Summarize" in prompt

    def test_qa_task_contains_question(self):
        prompt = self.build("qa", 512)
        assert "stripe width" in prompt

    def test_unknown_task_defaults_to_qa(self):
        """Unknown task name should not raise — falls through to else (qa)."""
        prompt = self.build("unknown_task", 512)
        assert isinstance(prompt, str) and len(prompt) > 0

    @pytest.mark.parametrize("target", [512, 2048, 8192])
    def test_scales_with_target_tokens(self, target):
        """Larger target_tokens should produce a longer prompt (up to MAX_REPS cap)."""
        small = self.build("qa", 512)
        large = self.build("qa", target)
        if target > 512:
            assert len(large) >= len(small)


# ===========================================================================
# build_needle_prompt
# ===========================================================================

class TestBuildNeedlePrompt:

    def test_returns_string(self):
        assert isinstance(build_needle_prompt("N", "word " * 100, 0.5), str)

    def test_needle_present(self):
        p = build_needle_prompt("MYNEEDLE", "word " * 200, 0.5)
        assert "MYNEEDLE" in p

    def test_depth_zero_needle_at_start(self):
        p = build_needle_prompt("START", "word " * 100, depth_pct=0.0)
        body = p.split("\n\n")[0]
        assert body.strip().startswith("START")

    def test_depth_one_needle_at_end(self):
        p = build_needle_prompt("END", "word " * 100, depth_pct=1.0)
        body = p.split("\n\n")[0]
        assert body.strip().endswith("END")

    def test_depth_half_needle_near_middle(self):
        words = ("word " * 200).split()
        p = build_needle_prompt("MID", "word " * 200, depth_pct=0.5)
        body_words = p.split("\n\n")[0].split()
        idx = body_words.index("MID")
        total = len(body_words)
        # Needle should be within 10% of midpoint
        assert 0.4 * total < idx < 0.6 * total, \
            f"needle at position {idx}/{total}"

    def test_target_tokens_trims_haystack(self):
        """Large haystack should be trimmed to stay near target_tokens."""
        huge = "word " * 50_000  # way more than 200 tokens
        p = build_needle_prompt("N", huge, 0.5, target_tokens=200)
        word_count = len(p.split())
        assert word_count < 500, f"prompt too long: {word_count} words"

    def test_question_present(self):
        p = build_needle_prompt("X", "word " * 50, 0.5)
        assert "secret password" in p

    def test_answer_marker_present(self):
        p = build_needle_prompt("X", "word " * 50, 0.5)
        assert "Answer:" in p

    @pytest.mark.parametrize("depth", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_valid_depths(self, depth):
        """No exception for any depth in [0, 1]."""
        p = build_needle_prompt("N", "a " * 100, depth)
        assert "N" in p


# ===========================================================================
# ServerConfig
# ===========================================================================

class TestServerConfig:

    def test_defaults(self):
        cfg = ServerConfig()
        assert cfg.default_bits == 3.5
        assert cfg.n_outliers == 0   # 0 = auto-compute from head_dim at runtime
        assert cfg.max_context_length == 131072

    def test_from_env_overrides(self, monkeypatch):
        monkeypatch.setenv("DEFAULT_BITS", "2.5")
        monkeypatch.setenv("N_OUTLIERS", "16")
        monkeypatch.setenv("MAX_CONTEXT_LENGTH", "65536")
        cfg = ServerConfig.from_env()
        assert cfg.default_bits == 2.5
        assert cfg.n_outliers == 16
        assert cfg.max_context_length == 65536

    def test_from_env_model_name(self, monkeypatch):
        monkeypatch.setenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
        cfg = ServerConfig.from_env()
        assert cfg.model_name == "meta-llama/Llama-3.1-8B-Instruct"

    def test_api_key_none_by_default(self):
        cfg = ServerConfig()
        assert cfg.api_key is None

    def test_dtype_options(self, monkeypatch):
        for dtype in ("float16", "bfloat16"):
            monkeypatch.setenv("MODEL_DTYPE", dtype)
            cfg = ServerConfig.from_env()
            assert cfg.model_dtype == dtype
