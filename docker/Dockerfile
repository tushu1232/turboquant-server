# ============================================================
# TurboQuant Inference Server — Dockerfile
# Base: NVIDIA CUDA 12.4 + cuDNN runtime + Python 3.11
# Target GPU: A100 80GB / H100 / RTX 3090 (compute 8.0+)
# ============================================================

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3-pip \
        git curl wget build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python && \
    ln -sf /usr/bin/pip3        /usr/bin/pip

WORKDIR /app

# Python deps (layer-cached)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY turboquant_corrected.py .
COPY app/                     app/

# Persistent volume mounts (defined in docker-compose)
#   /data          — codebook cache + HuggingFace model cache
#   /logs          — structured logs

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/data/hf_cache \
    TRANSFORMERS_CACHE=/data/hf_cache \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=5 \
    CMD curl -sf http://localhost:8000/health || exit 1

# Precompute codebooks if not already cached, then start server
CMD ["sh", "-c", \
    "python -c \"from turboquant_corrected import precompute_and_save_codebooks; \
                 import os; \
                 path='/data/turbo_codebooks.pt'; \
                 (not os.path.exists(path)) and precompute_and_save_codebooks(d=128, path=path)\" && \
     uvicorn app.server:app \
         --host 0.0.0.0 \
         --port ${PORT} \
         --workers 1 \
         --loop asyncio \
         --log-level info"]
