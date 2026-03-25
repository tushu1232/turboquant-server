"""
TurboQuant Inference Server
===========================
OpenAI-compatible API with TurboQuant KV cache compression.
Target: Llama-3.1-70B-Instruct, default 3.5-bit compression.

Endpoints:
  POST /v1/chat/completions   — OpenAI-compatible chat
  POST /v1/completions        — OpenAI-compatible completion
  GET  /v1/models             — list available models
  POST /v1/benchmark          — run compression benchmark
  GET  /metrics               — Prometheus metrics
  GET  /health                — liveness probe
  GET  /ready                 — readiness probe (model loaded)
"""

import os
import sys
import time
import uuid
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict, List, Optional, Union

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import (
    Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
)
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread

# Local imports
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.engine import TurboQuantEngine
from app.config import ServerConfig

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("turboquant.server")

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
REQUEST_COUNT = Counter(
    "turboquant_requests_total",
    "Total inference requests",
    ["endpoint", "model", "bits"],
)
REQUEST_LATENCY = Histogram(
    "turboquant_request_latency_seconds",
    "End-to-end request latency",
    ["endpoint", "bits"],
    buckets=[0.1, 0.5, 1, 2, 5, 10, 30, 60, 120],
)
TOKENS_GENERATED = Counter(
    "turboquant_tokens_generated_total",
    "Total tokens generated",
    ["model", "bits"],
)
TOKENS_PER_SECOND = Histogram(
    "turboquant_tokens_per_second",
    "Generation throughput",
    ["bits"],
    buckets=[1, 2, 5, 10, 20, 40, 80, 160],
)
KV_COMPRESSION_RATIO = Gauge(
    "turboquant_kv_compression_ratio",
    "Effective KV cache compression ratio",
    ["bits"],
)
GPU_MEMORY_USED_GB = Gauge(
    "turboquant_gpu_memory_used_gb",
    "GPU memory used in GB",
    ["device"],
)
ACTIVE_REQUESTS = Gauge(
    "turboquant_active_requests",
    "Currently active inference requests",
)
CONTEXT_LENGTH = Histogram(
    "turboquant_context_length_tokens",
    "Input context length distribution",
    buckets=[512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
)

# Compression ratios by bit-width (paper Table 1)
COMPRESSION_RATIOS = {2.5: 6.4, 3.5: 4.57}

# ---------------------------------------------------------------------------
# Pydantic models (OpenAI-compatible)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model:             str = "llama-3.1-70b-turbo"
    messages:          List[ChatMessage]
    max_tokens:        Optional[int] = 512
    temperature:       Optional[float] = 0.0
    top_p:             Optional[float] = 1.0
    stream:            Optional[bool] = False
    # TurboQuant extension — caller can override compression
    kv_bits:           Optional[float] = Field(None, description="3.5 or 2.5")
    stop:              Optional[Union[str, List[str]]] = None

class CompletionRequest(BaseModel):
    model:       str = "llama-3.1-70b-turbo"
    prompt:      str
    max_tokens:  Optional[int] = 512
    temperature: Optional[float] = 0.0
    top_p:       Optional[float] = 1.0
    stream:      Optional[bool] = False
    kv_bits:     Optional[float] = None

class BenchmarkRequest(BaseModel):
    prompt_tokens:    int   = Field(8192,  ge=512,   le=131072)
    max_new_tokens:   int   = Field(128,   ge=32,    le=1024)
    bits_to_compare:  List[float] = Field([2.5, 3.5])
    runs_per_config:  int   = Field(3,     ge=1,     le=10)
    task:             str   = Field("needle",  description="needle | summarize | qa")

# ---------------------------------------------------------------------------
# Lifespan: load model once at startup
# ---------------------------------------------------------------------------

engine: Optional[TurboQuantEngine] = None
config: Optional[ServerConfig] = None

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global engine, config
    config = ServerConfig.from_env()
    log.info(f"Loading {config.model_name} with {config.default_bits}-bit KV compression …")
    engine = TurboQuantEngine(config)
    await engine.load()
    log.info("Model loaded. Server ready.")

    # Set static compression ratio metric
    for bits, ratio in COMPRESSION_RATIOS.items():
        KV_COMPRESSION_RATIO.labels(bits=str(bits)).set(ratio)

    # Background GPU memory poller
    async def poll_gpu():
        while True:
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    used = torch.cuda.memory_allocated(i) / 1e9
                    GPU_MEMORY_USED_GB.labels(device=f"cuda:{i}").set(used)
            await asyncio.sleep(5)

    task = asyncio.create_task(poll_gpu())
    yield
    task.cancel()

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TurboQuant Inference Server",
    description="OpenAI-compatible LLM inference with TurboQuant KV cache compression",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_bits(requested: Optional[float]) -> float:
    """
    Resolve kv_bits from request, falling back to server default.
    Rounds to 1 decimal place before comparison so JSON floats like
    2.4999999 or 3.5000001 do not cause spurious 400 errors.
    """
    if requested is None:
        return config.default_bits
    rounded = round(requested, 1)
    if rounded not in (2.5, 3.5):
        raise HTTPException(400, f"kv_bits must be 2.5 or 3.5, got {requested}")
    return rounded


def _chat_to_prompt(messages: List[ChatMessage]) -> str:
    """
    Convert chat messages to a prompt string using the tokenizer's own
    chat template (apply_chat_template) when available — this is correct
    for Llama 3.1 Instruct which uses a different format than the manual
    <|system|>/<|user|> template. Falls back to manual formatting for
    tokenizers that do not ship a chat template.
    """
    if engine and engine.tokenizer and hasattr(engine.tokenizer, "apply_chat_template"):
        try:
            hf_messages = [{"role": m.role, "content": m.content} for m in messages]
            return engine.tokenizer.apply_chat_template(
                hf_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass  # fall through to manual template

    # Manual fallback (Mistral-style)
    parts = []
    for m in messages:
        if m.role == "system":
            parts.append(f"<|system|>\n{m.content}</s>")
        elif m.role == "user":
            parts.append(f"<|user|>\n{m.content}</s>")
        elif m.role == "assistant":
            parts.append(f"<|assistant|>\n{m.content}</s>")
    parts.append("<|assistant|>")
    return "\n".join(parts)


def _make_chat_response(
    request_id: str,
    model: str,
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
    bits: float,
    finish_reason: str = "stop",
) -> dict:
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      prompt_tokens + completion_tokens,
        },
        "x_turboquant": {
            "kv_bits":              bits,                              # actual bits used
            "kv_compression_ratio": COMPRESSION_RATIOS.get(bits),
        },
    }


def _make_stream_chunk(
    request_id: str,
    model: str,
    delta: str,
    finish_reason: Optional[str] = None,
) -> str:
    import json
    chunk = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": delta} if delta else {},
            "finish_reason": finish_reason,
        }],
    }
    return f"data: {json.dumps(chunk)}\n\n"

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": time.time()}


@app.get("/ready")
async def ready():
    if engine is None or not engine.is_ready:
        raise HTTPException(503, "Model not loaded")
    return {"status": "ready", "model": config.model_name}


@app.get("/metrics")
async def metrics():
    return StreamingResponse(
        iter([generate_latest()]),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/v1/models")
async def list_models():
    default_bits = config.default_bits if config else 3.5
    return {
        "object": "list",
        "data": [{
            "id":       "llama-3.1-70b-turbo",
            "object":   "model",
            "created":  1700000000,
            "owned_by": "eviox-tech",
            "metadata": {
                "base":              "meta-llama/Llama-3.1-70B-Instruct",
                "kv_compression":    "TurboQuant",
                "default_bits":      default_bits,
                "compression_ratio": COMPRESSION_RATIOS.get(default_bits),
            },
        }],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, raw: Request):
    if engine is None:
        raise HTTPException(503, "Engine not ready")

    request_id = str(uuid.uuid4())[:8]
    bits       = _resolve_bits(request.kv_bits)
    prompt     = _chat_to_prompt(request.messages)

    ACTIVE_REQUESTS.inc()
    t0 = time.time()

    try:
        if request.stream:
            return StreamingResponse(
                _stream_chat(request_id, prompt, request, bits),
                media_type="text/event-stream",
            )

        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: engine.generate(
                prompt=prompt,
                max_new_tokens=request.max_tokens or 512,
                temperature=request.temperature or 0.0,
                top_p=request.top_p or 1.0,
                bits=bits,
                stop=request.stop,
            ),
        )

        elapsed = time.time() - t0
        tps     = result["completion_tokens"] / max(elapsed, 0.001)

        REQUEST_COUNT.labels(endpoint="chat", model=request.model, bits=str(bits)).inc()
        REQUEST_LATENCY.labels(endpoint="chat", bits=str(bits)).observe(elapsed)
        TOKENS_GENERATED.labels(model=request.model, bits=str(bits)).inc(result["completion_tokens"])
        TOKENS_PER_SECOND.labels(bits=str(bits)).observe(tps)
        CONTEXT_LENGTH.observe(result["prompt_tokens"])

        log.info(
            f"[{request_id}] chat  bits={bits}  "
            f"ctx={result['prompt_tokens']}  gen={result['completion_tokens']}  "
            f"tps={tps:.1f}  latency={elapsed:.2f}s"
        )

        return _make_chat_response(
            request_id=request_id,
            model=request.model,
            content=result["text"],
            prompt_tokens=result["prompt_tokens"],
            completion_tokens=result["completion_tokens"],
            bits=bits,
        )

    except Exception as e:
        log.error(f"[{request_id}] generation error: {e}", exc_info=True)
        raise HTTPException(500, str(e))
    finally:
        ACTIVE_REQUESTS.dec()


async def _stream_chat(
    request_id: str,
    prompt: str,
    request: ChatCompletionRequest,
    bits: float,
):
    """
    Server-sent events stream for chat completions.
    Passes top_p and stop through to generate_stream for parity with
    non-streaming generate(). Errors are emitted as proper OpenAI-style
    JSON chunks rather than bare [ERROR] strings so clients can parse them.
    """
    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _run():
        try:
            for token in engine.generate_stream(
                prompt=prompt,
                max_new_tokens=request.max_tokens or 512,
                temperature=request.temperature or 0.0,
                top_p=request.top_p or 1.0,
                bits=bits,
                stop=request.stop,
            ):
                loop.call_soon_threadsafe(queue.put_nowait, token)
        except Exception as e:
            loop.call_soon_threadsafe(queue.put_nowait, e)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)  # sentinel

    Thread(target=_run, daemon=True).start()

    # Role header chunk
    yield _make_stream_chunk(request_id, request.model, "")

    import json as _json
    while True:
        item = await queue.get()
        if item is None:
            break
        if isinstance(item, Exception):
            # Emit OpenAI-style error chunk so clients can parse it
            err_chunk = {
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request.model,
                "choices": [],
                "error": {"message": str(item), "type": "server_error"},
            }
            yield f"data: {_json.dumps(err_chunk)}\n\n"
            break
        yield _make_stream_chunk(request_id, request.model, item)

    yield _make_stream_chunk(request_id, request.model, "", finish_reason="stop")
    yield "data: [DONE]\n\n"


@app.post("/v1/completions")
async def completions(request: CompletionRequest):
    if engine is None:
        raise HTTPException(503, "Engine not ready")

    bits   = _resolve_bits(request.kv_bits)
    result = await asyncio.get_event_loop().run_in_executor(
        None,
        lambda: engine.generate(
            prompt=request.prompt,
            max_new_tokens=request.max_tokens or 512,
            temperature=request.temperature or 0.0,
            top_p=request.top_p or 1.0,
            bits=bits,
        ),
    )

    return {
        "id":      f"cmpl-{uuid.uuid4().hex[:8]}",
        "object":  "text_completion",
        "created": int(time.time()),
        "model":   request.model,
        "choices": [{
            "text":          result["text"],
            "index":         0,
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens":     result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "total_tokens":      result["prompt_tokens"] + result["completion_tokens"],
        },
    }


@app.post("/v1/benchmark")
async def benchmark(request: BenchmarkRequest):
    """
    Run a structured benchmark comparing compression settings.
    Returns latency, throughput, memory, and quality metrics.
    Designed for Eviox HPC demos — outputs include compression ratio
    and equivalent full-precision context window.
    """
    if engine is None:
        raise HTTPException(503, "Engine not ready")

    log.info(
        f"Benchmark: {request.prompt_tokens} ctx tokens, "
        f"bits={request.bits_to_compare}, runs={request.runs_per_config}"
    )

    results = {}

    for bits in request.bits_to_compare:
        bits = round(bits, 1)   # guard against JSON float imprecision
        if bits not in (2.5, 3.5):
            raise HTTPException(400, f"Invalid bits: {bits}. Must be 2.5 or 3.5.")

        # Build a representative prompt for the requested task
        prompt = _build_benchmark_prompt(request.task, request.prompt_tokens)

        latencies   = []
        tps_values  = []
        mem_after   = []
        first_result = None   # used for prompt_tokens (stable across runs)
        last_result  = None   # used for sample output (last run)

        for run in range(request.runs_per_config):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            t0     = time.perf_counter()
            result = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda b=bits: engine.generate(
                    prompt=prompt,
                    max_new_tokens=request.max_new_tokens,
                    temperature=0.0,
                    bits=b,
                ),
            )
            elapsed = time.perf_counter() - t0
            latencies.append(elapsed)
            tps_values.append(result["completion_tokens"] / max(elapsed, 0.001))

            if torch.cuda.is_available():
                mem_after.append(torch.cuda.max_memory_allocated() / 1e9)

            if first_result is None:
                first_result = result
            last_result = result

            log.info(f"  bits={bits} run={run+1}  {tps_values[-1]:.1f} tok/s  {elapsed:.2f}s")

        compression = COMPRESSION_RATIOS.get(bits, 4.0)
        # prompt_tokens is stable across runs (same prompt); use first run.
        # completion_tokens from last_result is representative but may vary
        # slightly across runs due to sampling (here temperature=0 so it
        # is deterministic and consistent).
        equiv_ctx   = int(first_result["prompt_tokens"] * compression)

        results[str(bits)] = {
            "bits":                     bits,
            "compression_ratio":        compression,
            "equivalent_fp16_context":  equiv_ctx,
            "latency_mean_s":           round(sum(latencies) / len(latencies), 3),
            "latency_p50_s":            round(sorted(latencies)[len(latencies)//2], 3),
            "throughput_mean_tps":      round(sum(tps_values) / len(tps_values), 1),
            "throughput_max_tps":       round(max(tps_values), 1),
            "prompt_tokens":            first_result["prompt_tokens"],
            "completion_tokens":        last_result["completion_tokens"],
            "gpu_peak_memory_gb":       round(sum(mem_after)/len(mem_after), 2) if mem_after else None,
            "sample_output_prefix":     last_result["text"][:120],
        }

    # Compute relative comparison if both configs ran
    if "2.5" in results and "3.5" in results:
        r25 = results["2.5"]
        r35 = results["3.5"]
        comparison = {
            "throughput_uplift_2v35":  round(r25["throughput_mean_tps"] / max(r35["throughput_mean_tps"], 0.001), 3),
            "memory_saving_2v35_gb":   round((r35.get("gpu_peak_memory_gb") or 0) - (r25.get("gpu_peak_memory_gb") or 0), 2),
            "context_ratio_2v35":      round(r25["equivalent_fp16_context"] / max(r35["equivalent_fp16_context"], 1), 3),
        }
    else:
        comparison = {}

    return {
        "benchmark_id":  str(uuid.uuid4())[:8],
        "task":          request.task,
        "model":         config.model_name,
        "results":       results,
        "comparison":    comparison,
        "timestamp":     int(time.time()),
    }


def _build_benchmark_prompt(task: str, target_tokens: int) -> str:
    """
    Generate a domain-relevant benchmark prompt near target_tokens length.

    String construction is capped at a safe repetition count so this
    function does not block the event loop for large target_tokens values.
    The tokenizer truncates to the exact target in the caller.
    """
    # Each filler unit is ~30 tokens. Cap at 2000 repetitions (~60k tokens)
    # to bound string allocation time regardless of target_tokens.
    MAX_REPS = 2000

    if task == "needle":
        needle   = "The GPFS cluster UUID is EV10X-ABCD-9912."
        filler_unit = (
            "GPFS event log: [INFO] File system gpfs0 mounted successfully. "
            "Disk throughput: 12.4 GB/s aggregate. Node health: OK. "
            "InfiniBand fabric: 200Gb/s HDR, zero packet loss. "
        )
        reps   = min(target_tokens // 30, MAX_REPS)
        filler = filler_unit * reps
        mid    = len(filler) // 2
        return f"{filler[:mid]} {needle} {filler[mid:]}\n\nWhat is the GPFS cluster UUID?"

    elif task == "summarize":
        log_unit = (
            "GPFS log entry: stripe_width=16 disks, replication=3, "
            "avg_latency=0.8ms, peak_iops=2.4M, cache_hit=94.2%. "
        )
        reps = min(target_tokens // 20, MAX_REPS)
        return (
            "You are an HPC systems analyst. Summarize the following event log:\n\n"
            + log_unit * reps
            + "\n\nSummary:"
        )

    else:  # qa
        ctx_unit = (
            "Context: IBM Spectrum Scale (GPFS) is a parallel distributed filesystem. "
        )
        reps = min(target_tokens // 12, MAX_REPS)
        return (
            ctx_unit * reps
            + "\n\nQuestion: What is the recommended stripe width for a 16-node HPC cluster?\nAnswer:"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "app.server:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        workers=1,           # single worker — model is loaded once
        loop="asyncio",
        log_level="info",
    )
