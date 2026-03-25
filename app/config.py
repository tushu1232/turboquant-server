"""
ServerConfig — all tunable parameters, sourced from environment variables.
Allows docker-compose overrides without code changes.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ServerConfig:
    # Model
    model_name:        str   = "meta-llama/Llama-3.1-70B-Instruct"
    model_dtype:       str   = "float16"          # float16 | bfloat16
    device_map:        str   = "auto"             # auto | cuda:0 | balanced

    # TurboQuant
    default_bits:      float = 3.5               # 2.5 | 3.5
    n_outliers:        int   = 0                 # 0 = auto-compute from head_dim and bits
    codebook_path:     str   = "/data/turbo_codebooks.pt"
    calibration_tokens:int   = 256

    # Generation limits
    max_context_length:int   = 131072
    max_new_tokens:    int   = 4096

    # Server
    host:              str   = "0.0.0.0"
    port:              int   = 8000
    workers:           int   = 1

    # Auth (optional bearer token)
    api_key:           Optional[str] = None

    @classmethod
    def from_env(cls) -> "ServerConfig":
        return cls(
            model_name         = os.getenv("MODEL_NAME",         "meta-llama/Llama-3.1-70B-Instruct"),
            model_dtype        = os.getenv("MODEL_DTYPE",        "float16"),
            device_map         = os.getenv("DEVICE_MAP",         "auto"),
            default_bits       = float(os.getenv("DEFAULT_BITS", "3.5")),
            n_outliers         = int(os.getenv("N_OUTLIERS",     "0")),
            codebook_path      = os.getenv("CODEBOOK_PATH",      "/data/turbo_codebooks.pt"),
            calibration_tokens = int(os.getenv("CALIBRATION_TOKENS", "256")),
            max_context_length = int(os.getenv("MAX_CONTEXT_LENGTH", "131072")),
            max_new_tokens     = int(os.getenv("MAX_NEW_TOKENS",     "4096")),
            host               = os.getenv("HOST",               "0.0.0.0"),
            port               = int(os.getenv("PORT",           "8000")),
            workers            = int(os.getenv("WORKERS",        "1")),
            api_key            = os.getenv("API_KEY",            None),
        )
