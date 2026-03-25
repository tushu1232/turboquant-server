#!/usr/bin/env python3
"""
TurboQuant Benchmark CLI
========================
Hits the /v1/benchmark endpoint and formats results for HPC demo use.

Usage:
    python scripts/run_benchmark.py --url http://localhost:8000
    python scripts/run_benchmark.py --url http://localhost:8000 \\
        --task needle --prompt-tokens 32768 --runs 5
    python scripts/run_benchmark.py --url http://localhost:8000 \\
        --task qa --bits 2.5 3.5

Results are printed as a table and optionally saved as JSON.
"""

import argparse
import json
import sys
import time
from datetime import datetime

try:
    import httpx
except ImportError:
    print("pip install httpx")
    sys.exit(1)


def parse_args():
    p = argparse.ArgumentParser(description="TurboQuant Benchmark CLI")
    p.add_argument("--url",           default="http://localhost:8000")
    p.add_argument("--task",          default="needle",
                   choices=["needle", "summarize", "qa"])
    p.add_argument("--prompt-tokens", type=int, default=8192)
    p.add_argument("--max-new-tokens",type=int, default=128)
    p.add_argument("--bits",          nargs="+", type=float, default=[2.5, 3.5])
    p.add_argument("--runs",          type=int, default=3)
    p.add_argument("--api-key",       default=None)
    p.add_argument("--output",        default=None, help="Save JSON results to file")
    p.add_argument("--timeout",       type=int, default=300)
    return p.parse_args()


def fmt_bar(value: float, max_val: float, width: int = 20) -> str:
    filled = int(round(value / max_val * width)) if max_val > 0 else 0
    return "█" * filled + "░" * (width - filled)


def print_results(data: dict):
    results    = data["results"]
    comparison = data.get("comparison", {})

    print(f"\n{'='*70}")
    print(f"  TurboQuant Benchmark  —  {data['task'].upper()}")
    print(f"  Model : {data['model']}")
    print(f"  Run ID: {data['benchmark_id']}   {datetime.fromtimestamp(data['timestamp'])}")
    print(f"{'='*70}")

    max_tps = max(r["throughput_max_tps"] for r in results.values()) or 1

    for bits_str, r in sorted(results.items()):
        bits = float(bits_str)
        print(f"\n  ┌─ {bits}-bit  (compression {r['compression_ratio']}×)")
        print(f"  │  Latency      p50 {r['latency_p50_s']:.2f}s   mean {r['latency_mean_s']:.2f}s")
        print(f"  │  Throughput   {r['throughput_mean_tps']:.1f} tok/s  "
              f"[{fmt_bar(r['throughput_mean_tps'], max_tps)}]")
        print(f"  │  Equiv ctx    {r['equivalent_fp16_context']:,} tokens of FP16 KV")
        if r["gpu_peak_memory_gb"]:
            print(f"  │  GPU peak     {r['gpu_peak_memory_gb']:.1f} GB")
        print(f"  │  Prompt len   {r['prompt_tokens']:,} tokens")
        print(f"  │  Output       {r['sample_output_prefix'][:80]}…")
        print(f"  └─")

    if comparison:
        print(f"\n  ── Comparison (2.5-bit vs 3.5-bit) ──")
        uplift = comparison.get("throughput_uplift_2v35", 1.0)
        mem    = comparison.get("memory_saving_2v35_gb", 0.0)
        print(f"  Throughput delta : {uplift:.3f}×  "
              f"({'faster' if uplift>1 else 'slower'} at 2.5-bit)")
        if mem:
            print(f"  Memory saving    : {abs(mem):.2f} GB "
                  f"({'less' if mem<0 else 'more'} at 2.5-bit)")

    print(f"\n{'='*70}\n")


def main():
    args    = parse_args()
    headers = {}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    payload = {
        "prompt_tokens":   args.prompt_tokens,
        "max_new_tokens":  args.max_new_tokens,
        "bits_to_compare": args.bits,
        "runs_per_config": args.runs,
        "task":            args.task,
    }

    print(f"Connecting to {args.url} …")
    print(f"Task: {args.task}  |  Tokens: {args.prompt_tokens}  |  "
          f"Bits: {args.bits}  |  Runs: {args.runs}")

    try:
        with httpx.Client(timeout=args.timeout) as client:
            # Health check
            r = client.get(f"{args.url}/health")
            r.raise_for_status()
            print(f"Server: {r.json()}")

            # Ready check
            r = client.get(f"{args.url}/ready")
            if r.status_code != 200:
                print("Server not ready — model may still be loading.")
                sys.exit(1)

            # Run benchmark
            print("\nRunning benchmark (this may take several minutes) …\n")
            t0 = time.perf_counter()
            r  = client.post(
                f"{args.url}/v1/benchmark",
                json=payload,
                headers=headers,
            )
            r.raise_for_status()
            elapsed = time.perf_counter() - t0
            print(f"Benchmark completed in {elapsed:.1f}s")

            data = r.json()
            print_results(data)

            if args.output:
                with open(args.output, "w") as f:
                    json.dump(data, f, indent=2)
                print(f"Results saved to {args.output}")

    except httpx.ConnectError:
        print(f"Could not connect to {args.url}. Is the server running?")
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"HTTP error: {e.response.status_code}  {e.response.text}")
        sys.exit(1)


if __name__ == "__main__":
    main()
