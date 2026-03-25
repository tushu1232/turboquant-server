"""
tests/test_server_integration.py
=================================
Integration tests that require a running server.
Run with:
    TEST_SERVER_URL=http://localhost:8000 pytest tests/test_server_integration.py -m integration

All tests use the `live_client` fixture from conftest.py which auto-skips
if the server is not reachable.
"""

import time
import json
import pytest

pytestmark = pytest.mark.integration


# ===========================================================================
# Health and readiness
# ===========================================================================

class TestHealthEndpoints:

    def test_health_returns_200(self, live_client):
        r = live_client.get("/health")
        assert r.status_code == 200

    def test_health_has_status_ok(self, live_client):
        r = live_client.get("/health")
        assert r.json()["status"] == "ok"

    def test_health_has_timestamp(self, live_client):
        r = live_client.get("/health")
        ts = r.json()["timestamp"]
        assert abs(ts - time.time()) < 10

    def test_ready_returns_200_when_loaded(self, live_client):
        r = live_client.get("/ready")
        assert r.status_code == 200

    def test_ready_has_model_name(self, live_client):
        r = live_client.get("/ready")
        assert "model" in r.json()


# ===========================================================================
# Metrics
# ===========================================================================

class TestMetrics:

    def test_metrics_returns_200(self, live_client):
        r = live_client.get("/metrics")
        assert r.status_code == 200

    def test_metrics_content_type_prometheus(self, live_client):
        r = live_client.get("/metrics")
        assert "text/plain" in r.headers["content-type"]

    def test_metrics_contains_turboquant_counters(self, live_client):
        r = live_client.get("/metrics")
        body = r.text
        for metric in [
            "turboquant_requests_total",
            "turboquant_kv_compression_ratio",
            "turboquant_gpu_memory_used_gb",
        ]:
            assert metric in body, f"missing metric: {metric}"

    def test_compression_ratio_35_present(self, live_client):
        r = live_client.get("/metrics")
        assert "4.57" in r.text or "kv_compression_ratio" in r.text


# ===========================================================================
# Models endpoint
# ===========================================================================

class TestModelsEndpoint:

    def test_returns_200(self, live_client):
        assert live_client.get("/v1/models").status_code == 200

    def test_returns_list_object(self, live_client):
        r = live_client.get("/v1/models")
        assert r.json()["object"] == "list"

    def test_has_at_least_one_model(self, live_client):
        r = live_client.get("/v1/models")
        assert len(r.json()["data"]) >= 1

    def test_model_has_metadata(self, live_client):
        r = live_client.get("/v1/models")
        meta = r.json()["data"][0]["metadata"]
        assert "default_bits" in meta
        assert "compression_ratio" in meta

    def test_compression_ratio_matches_default_bits(self, live_client):
        r = live_client.get("/v1/models")
        meta = r.json()["data"][0]["metadata"]
        bits  = meta["default_bits"]
        ratio = meta["compression_ratio"]
        expected = {2.5: 6.4, 3.5: 4.57}.get(bits)
        if expected:
            assert abs(ratio - expected) < 0.01


# ===========================================================================
# Chat completions
# ===========================================================================

class TestChatCompletions:

    def _chat(self, live_client, messages, **kwargs):
        payload = {
            "model":      "llama-3.1-70b-turbo",
            "messages":   messages,
            "max_tokens": 30,
            **kwargs,
        }
        return live_client.post("/v1/chat/completions", json=payload)

    def test_basic_chat_200(self, live_client):
        r = self._chat(live_client, [{"role": "user", "content": "Say hi"}])
        assert r.status_code == 200

    def test_response_has_choices(self, live_client):
        r = self._chat(live_client, [{"role": "user", "content": "Say hi"}])
        assert "choices" in r.json()

    def test_response_has_usage(self, live_client):
        r = self._chat(live_client, [{"role": "user", "content": "Say hi"}])
        usage = r.json()["usage"]
        assert "prompt_tokens" in usage and "completion_tokens" in usage

    def test_usage_total_correct(self, live_client):
        r = self._chat(live_client, [{"role": "user", "content": "Say hi"}])
        u = r.json()["usage"]
        assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]

    def test_x_turboquant_present(self, live_client):
        r = self._chat(live_client, [{"role": "user", "content": "hi"}])
        assert "x_turboquant" in r.json()

    def test_x_turboquant_reflects_35_bits(self, live_client):
        r = self._chat(live_client, [{"role": "user", "content": "hi"}], kv_bits=3.5)
        assert r.json()["x_turboquant"]["kv_bits"] == 3.5

    def test_x_turboquant_reflects_25_bits(self, live_client):
        """When requesting 2.5-bit, response must report 2.5 not server default."""
        r = self._chat(live_client, [{"role": "user", "content": "hi"}], kv_bits=2.5)
        assert r.json()["x_turboquant"]["kv_bits"] == 2.5

    def test_float_tolerance_kv_bits(self, live_client):
        """3.4999999 should be accepted (rounds to 3.5), not cause 400."""
        r = self._chat(live_client, [{"role": "user", "content": "hi"}], kv_bits=3.4999999)
        assert r.status_code == 200

    def test_invalid_kv_bits_returns_400(self, live_client):
        r = self._chat(live_client, [{"role": "user", "content": "hi"}], kv_bits=1.0)
        assert r.status_code == 400

    def test_system_message_accepted(self, live_client):
        r = self._chat(live_client, [
            {"role": "system",  "content": "You are a helpful assistant."},
            {"role": "user",    "content": "What is 2+2?"},
        ])
        assert r.status_code == 200

    def test_content_non_empty(self, live_client):
        r = self._chat(live_client, [{"role": "user", "content": "Say one word."}])
        content = r.json()["choices"][0]["message"]["content"]
        assert len(content.strip()) > 0

    def test_role_is_assistant(self, live_client):
        r = self._chat(live_client, [{"role": "user", "content": "hi"}])
        assert r.json()["choices"][0]["message"]["role"] == "assistant"

    def test_no_model_required_field(self, live_client):
        """Missing messages field must return validation error."""
        r = live_client.post("/v1/chat/completions", json={"model": "m"})
        assert r.status_code == 422

    @pytest.mark.slow
    def test_streaming_returns_sse(self, live_client):
        """Streaming response must arrive as text/event-stream chunks."""
        import httpx
        with live_client.stream("POST", "/v1/chat/completions", json={
            "model":      "llama-3.1-70b-turbo",
            "messages":   [{"role": "user", "content": "Count: 1, 2, 3"}],
            "max_tokens": 20,
            "stream":     True,
        }) as r:
            assert r.status_code == 200
            chunks = []
            for line in r.iter_lines():
                if line.startswith("data:") and "[DONE]" not in line:
                    data = json.loads(line[5:].strip())
                    chunks.append(data)
            assert len(chunks) > 0
            # Last data chunk before [DONE] should have finish_reason
            last = chunks[-1]
            assert last["choices"][0]["finish_reason"] == "stop"


# ===========================================================================
# Completions endpoint
# ===========================================================================

class TestCompletions:

    def test_basic_completion_200(self, live_client):
        r = live_client.post("/v1/completions", json={
            "model":      "llama-3.1-70b-turbo",
            "prompt":     "GPFS stands for",
            "max_tokens": 10,
        })
        assert r.status_code == 200

    def test_response_has_choices(self, live_client):
        r = live_client.post("/v1/completions", json={
            "model": "m", "prompt": "Hello", "max_tokens": 5,
        })
        assert "choices" in r.json()

    def test_text_non_empty(self, live_client):
        r = live_client.post("/v1/completions", json={
            "model": "m", "prompt": "Complete: The sky is", "max_tokens": 5,
        })
        assert len(r.json()["choices"][0]["text"].strip()) > 0


# ===========================================================================
# Benchmark endpoint
# ===========================================================================

class TestBenchmark:

    @pytest.fixture
    def small_bench(self):
        return {
            "prompt_tokens":   512,
            "max_new_tokens":  16,
            "bits_to_compare": [3.5],
            "runs_per_config": 1,
            "task":            "qa",
        }

    def test_benchmark_200(self, live_client, small_bench):
        r = live_client.post("/v1/benchmark", json=small_bench)
        assert r.status_code == 200

    def test_benchmark_has_results(self, live_client, small_bench):
        r = live_client.post("/v1/benchmark", json=small_bench)
        assert "results" in r.json()

    def test_benchmark_35_key_present(self, live_client, small_bench):
        r = live_client.post("/v1/benchmark", json=small_bench)
        assert "3.5" in r.json()["results"]

    def test_benchmark_metrics_present(self, live_client, small_bench):
        r = live_client.post("/v1/benchmark", json=small_bench)
        result = r.json()["results"]["3.5"]
        for key in ("latency_mean_s", "throughput_mean_tps",
                    "compression_ratio", "equivalent_fp16_context"):
            assert key in result, f"missing key: {key}"

    def test_benchmark_compression_ratio_correct(self, live_client, small_bench):
        r = live_client.post("/v1/benchmark", json=small_bench)
        ratio = r.json()["results"]["3.5"]["compression_ratio"]
        assert abs(ratio - 4.57) < 0.01

    def test_benchmark_invalid_bits_400(self, live_client):
        r = live_client.post("/v1/benchmark", json={
            "prompt_tokens": 512, "max_new_tokens": 16,
            "bits_to_compare": [1.0], "runs_per_config": 1, "task": "qa",
        })
        assert r.status_code == 400

    def test_benchmark_float_bits_tolerance(self, live_client):
        """3.4999999 in bits_to_compare should be accepted."""
        r = live_client.post("/v1/benchmark", json={
            "prompt_tokens": 512, "max_new_tokens": 16,
            "bits_to_compare": [3.4999999], "runs_per_config": 1, "task": "qa",
        })
        assert r.status_code == 200

    @pytest.mark.slow
    def test_benchmark_comparison_both_bits(self, live_client):
        r = live_client.post("/v1/benchmark", json={
            "prompt_tokens": 512, "max_new_tokens": 16,
            "bits_to_compare": [2.5, 3.5], "runs_per_config": 1, "task": "qa",
        })
        assert r.status_code == 200
        data = r.json()
        assert "2.5" in data["results"] and "3.5" in data["results"]
        assert "comparison" in data
        assert "throughput_uplift_2v35" in data["comparison"]

    def test_benchmark_has_benchmark_id(self, live_client, small_bench):
        r = live_client.post("/v1/benchmark", json=small_bench)
        assert "benchmark_id" in r.json()

    def test_benchmark_prompt_tokens_min_validation(self, live_client):
        """prompt_tokens < 512 must fail validation."""
        r = live_client.post("/v1/benchmark", json={
            "prompt_tokens": 100, "max_new_tokens": 16,
            "bits_to_compare": [3.5], "runs_per_config": 1, "task": "qa",
        })
        assert r.status_code == 422


# ===========================================================================
# Prometheus metrics increment after requests
# ===========================================================================

class TestMetricsIncrement:

    @pytest.mark.slow
    def test_request_counter_increments(self, live_client):
        """After a chat request, turboquant_requests_total should increment."""
        def get_count():
            r = live_client.get("/metrics")
            for line in r.text.splitlines():
                if "turboquant_requests_total" in line and not line.startswith("#"):
                    try:
                        return float(line.split()[-1])
                    except ValueError:
                        pass
            return 0.0

        before = get_count()
        live_client.post("/v1/chat/completions", json={
            "model":      "llama-3.1-70b-turbo",
            "messages":   [{"role": "user", "content": "hi"}],
            "max_tokens": 5,
        })
        after = get_count()
        assert after > before
