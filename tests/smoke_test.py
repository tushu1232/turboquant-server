#!/usr/bin/env python3
"""
Smoke tests — run against a live server to validate all endpoints.
Usage:
    python tests/smoke_test.py --url http://localhost:8000
"""

import argparse
import json
import sys
import httpx


BASE = "http://localhost:8000"


def check(name: str, ok: bool, detail: str = ""):
    mark = "✅" if ok else "❌"
    print(f"  {mark}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=BASE)
    p.add_argument("--api-key", default=None)
    args = p.parse_args()

    headers = {}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    with httpx.Client(base_url=args.url, timeout=300, headers=headers) as c:
        print(f"\nSmoke tests → {args.url}\n")

        # Health
        r = c.get("/health")
        check("GET /health", r.status_code == 200, r.text[:60])

        # Ready
        r = c.get("/ready")
        check("GET /ready", r.status_code == 200, r.text[:60])

        # Metrics
        r = c.get("/metrics")
        check("GET /metrics", r.status_code == 200,
              f"turboquant_requests_total in body: {'turboquant_requests_total' in r.text}")

        # Models
        r = c.get("/v1/models")
        check("GET /v1/models", r.status_code == 200,
              r.json()["data"][0]["id"])

        # Chat completions — 3.5-bit
        r = c.post("/v1/chat/completions", json={
            "model": "llama-3.1-70b-turbo",
            "messages": [
                {"role": "system",  "content": "You are a concise GPFS expert."},
                {"role": "user",    "content": "What is stripe width in GPFS? One sentence."},
            ],
            "max_tokens": 60,
            "kv_bits": 3.5,
        })
        check("POST /v1/chat/completions (3.5-bit)", r.status_code == 200)
        body = r.json()
        check("  → has choices",      "choices"      in body)
        check("  → has usage",        "usage"        in body)
        check("  → has x_turboquant", "x_turboquant" in body)
        # x_turboquant must reflect the actual bits used, not server default
        check("  → x_turboquant.kv_bits == 3.5",
              body["x_turboquant"]["kv_bits"] == 3.5,
              f"got {body['x_turboquant'].get('kv_bits')}")
        print(f"       Output: {body['choices'][0]['message']['content'][:100]}")

        # Chat completions — 2.5-bit (tests missing codebook[1] fix)
        r = c.post("/v1/chat/completions", json={
            "model": "llama-3.1-70b-turbo",
            "messages": [{"role": "user", "content": "Name one GPFS feature."}],
            "max_tokens": 30,
            "kv_bits": 2.5,
        })
        check("POST /v1/chat/completions (2.5-bit)", r.status_code == 200)
        body25 = r.json()
        check("  → x_turboquant.kv_bits == 2.5",
              body25["x_turboquant"]["kv_bits"] == 2.5,
              f"got {body25['x_turboquant'].get('kv_bits')}")

        # Float tolerance — 3.4999999 should round to 3.5, not 400
        r = c.post("/v1/chat/completions", json={
            "model":    "llama-3.1-70b-turbo",
            "messages": [{"role": "user", "content": "hi"}],
            "kv_bits":  3.4999999,
        })
        check("POST /v1/chat/completions (float tolerance 3.4999999 → 3.5)",
              r.status_code == 200, f"got {r.status_code}")

        # Completions
        r = c.post("/v1/completions", json={
            "model":      "llama-3.1-70b-turbo",
            "prompt":     "GPFS stands for",
            "max_tokens": 20,
            "kv_bits":    3.5,
        })
        check("POST /v1/completions", r.status_code == 200)
        print(f"       Output: {r.json()['choices'][0]['text'][:80]}")

        # Benchmark (small, quick)
        r = c.post("/v1/benchmark", json={
            "prompt_tokens":   512,
            "max_new_tokens":  32,
            "bits_to_compare": [3.5],
            "runs_per_config": 1,
            "task":            "qa",
        })
        check("POST /v1/benchmark", r.status_code == 200)
        bdata = r.json()
        check("  → has results",    "results"  in bdata)
        check("  → has 3.5 result", "3.5"      in bdata["results"])
        r35 = bdata["results"]["3.5"]
        print(f"       Throughput: {r35['throughput_mean_tps']:.1f} tok/s  "
              f"Compression: {r35['compression_ratio']}×")

        # Invalid bits → 400
        r = c.post("/v1/chat/completions", json={
            "model":    "llama-3.1-70b-turbo",
            "messages": [{"role": "user", "content": "hi"}],
            "kv_bits":  1.0,  # invalid
        })
        check("POST /v1/chat/completions (invalid kv_bits → 400)",
              r.status_code == 400, f"got {r.status_code}")

        print("\n✅  All smoke tests passed\n")


if __name__ == "__main__":
    main()
