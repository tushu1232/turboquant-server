# CHANGELOG

## [1.2.0] — 2026-03-25

### Fixed — Round 3 (independent engineering review)

#### Critical (documented/mitigated)

**[engine.py] `generate_stream` holds lock for full stream duration — blocks all other requests**
- Confirmed intentional: concurrent `model.generate()` calls cause OOM on single-GPU.
- Added detailed docstring warning operators that a long streaming response blocks
  all other inference for its full duration.
- Added note about executor-pool deadlock risk and why calling from a Thread (not
  the asyncio executor) is the correct architecture for SSE streaming.

**[turboquant_corrected.py:558] `_seen_tokens` relies on undocumented layer-0-first assumption**
- `_seen_tokens` increments only when `layer_idx == 0`, assuming layers are always
  called in ascending order. This holds for standard auto-regressive models but
  breaks for pipeline-parallel or layer-skipping configurations.
- Added explicit comment documenting the assumption and the unsupported configurations.

#### High

**[turboquant_corrected.py:314] `TurboQuantKV.bits` float equality unsafe for computed floats**
- `if bits == 2.5` / `elif bits == 3.5` would raise `ValueError` for values like
  `2.4999999` from any caller passing a computed float.
- Fixed: `bits_rounded = round(bits, 1)` applied before comparison.

**[engine.py:172] `_make_cache` float equality `bits == 3.5` unsafe**
- Same root cause as above — unrounded computed floats would silently select the
  wrong codebook dict.
- Fixed: `round(bits, 1) == 3.5`.

**[turboquant_corrected.py:129] `load_codebooks` TOCTOU race on file write**
- Two processes starting simultaneously could race on writing the codebook file,
  corrupting it for the slower writer.
- Fixed: write to `path + ".tmp"` then `os.replace(tmp, path)` — atomic on POSIX.

**[turboquant_corrected.py:129] `load_codebooks` no shape validation after loading**
- A corrupted or partially-written cache file would pass the `d` check and produce
  wrong-shaped codebooks, causing a silent dimension error deep in `TurboQuantMSE`.
- Fixed: each loaded codebook is validated against `(1 << bw,)` before being
  accepted; shape-mismatched entries are dropped and recomputed.

**[turboquant_corrected.py:439] Calibration hooks not removed on exception**
- If `model(**inputs)` raised (OOM, NaN, etc.), forward hooks were never removed,
  causing them to fire on all subsequent forward passes — corrupting inference.
- Fixed: `model(**inputs, use_cache=False)` wrapped in `try/finally`.

#### Medium

**[server.py:542] Benchmark `result` always taken from last run**
- `prompt_tokens` from the last run was used for `equiv_ctx`. While consistent
  (same prompt), the pattern was fragile.
- Fixed: `first_result` captures the first run for `prompt_tokens`; `last_result`
  for the sample output. Removed unused `mem_before` list.

**[turboquant_corrected.py:196] float16 precision loss in codebook `argmin`**
- If input `x` was float16, the matmul and centroid subtraction happened in float16,
  risking misassignment between tightly-spaced centroids at b=4.
- Fixed: `x.float()` cast in `TurboQuantMSE.quant` before rotation and distance
  computation ensures float32 arithmetic throughout.

**[engine.py:49] `StopOnSequences` only checked batch index 0**
- For `bsz > 1`, stop sequences in sequences 1..N were silently ignored.
- Fixed: now iterates all batch indices; returns `True` only when every sequence
  in the batch has matched a stop sequence. Server uses `bsz=1` so this was
  benign in production, but the class is now correct for general use.

**[turboquant_corrected.py:604] `_get_full_kv` integer division silent truncation**
- `total_seq = k_h.shape[0] // bsz` silently truncated if shape was not evenly
  divisible by `bsz` (which can occur with mixed batch sizes across update calls).
- Fixed: `assert k_h.shape[0] % bsz == 0` added with a descriptive error message.

#### Low

**[turboquant_corrected.py:29] `import random` unused**
- Removed.

**[engine.py:13] `Generator` type import unused**
- Removed from `from typing import ...` line.

**[turboquant_corrected.py:352] No documentation of unit-norm assumption in `quant`**
- The TurboQuant paper proves optimality for unit-norm inputs; KV projections are
  not unit-norm. The algorithm still functions but compression quality degrades for
  very high-magnitude vectors.
- Added docstring to `TurboQuantKV.quant` explaining this trade-off.

**[server.py] Benchmark `bits_to_compare` loop lacked `round()` — inconsistent with `_resolve_bits`**
- `for bits in request.bits_to_compare` used raw JSON float values; `2.4999999` would
  pass `if bits not in (2.5, 3.5)` and then fail silently in `_make_cache`.
- Fixed: `bits = round(bits, 1)` applied at the top of the loop. Consistent with all
  other bits comparisons in the codebase. Found during integration testing.

**[turboquant_corrected.py] All heads shared identical rotation and QJL matrices — real correctness bug**
- `TurboQuantKV.__init__` hardcoded `mse_seed=42, qjl_seed=43` for all heads,
  meaning every (layer, head) pair used the same Pi and S matrices.
- This violates per-head isolation: head 0 and head 31 would quantise and
  dequantise using the same rotation, defeating the purpose of having separate
  quantisers.
- Fixed: `base_seed` parameter added to `TurboQuantKV.__init__`. `TurboQuantCache`
  computes `head_base_seed = 100 + (layer_idx * num_heads + h) * 4` and passes it
  per (layer, head), giving 4 unique consecutive seeds for q_out MSE, q_out QJL,
  q_reg MSE, q_reg QJL. Found during test suite development.

**[turboquant_corrected.py] `TurboQuantCache.__init__` broke on transformers >= 5.0**
- transformers 5.x changed `Cache.__init__` to require `layers` or
  `layer_class_to_replicate`. Calling `super().__init__()` raised `ValueError`.
- Fixed: replaced with `object.__init__(self)` since `TurboQuantCache` manages
  its own storage and doesn't use the HF 5.x layer system.

**[tests/] 155-test suite added covering all components**
- `test_codebooks.py` — beta_pdf, Lloyd-Max codebooks, load/save/validate/atomic write
- `test_quantisers.py` — TurboQuantMSE, TurboQuantProd (shapes, bounds, unbiasedness, QJL scale)
- `test_kv_cache.py` — TurboQuantKV (construction, channel split, quant/dequant), TurboQuantCache (HF contract, per-head isolation, shape assertions)
- `test_engine_utils.py` — StopOnSequences, _resolve_bits, _make_chat_response, _build_benchmark_prompt, build_needle_prompt, ServerConfig
- `test_server_integration.py` — all HTTP endpoints (skip if no server)
- `test_gpu_e2e.py` — GPU cache, needle retrieval, distortion on real activations, engine (skip if no CUDA)
- `Makefile` — `make test-unit`, `make test-smoke`, `make test-gpu`, `make test-release`


- `n_outliers >= head_dim` produces `n_regular = 0`, causing `TurboQuantProd` to fail
  with a cryptic `d=0` error deep in matrix construction.
- Fixed: explicit `ValueError` raised at `__init__` time with a clear message.
  Found during integration testing — the error was raised but via the wrong path.


- For `target_tokens=131072`, the filler repetition loop built ~500KB Python strings
  in the main event loop thread before tokenisation, causing latency spikes.
- Fixed: `MAX_REPS = 2000` cap on repetitions (~60k tokens). Tokenizer truncation
  at the call site handles any remaining excess.

---

## [1.1.0] — 2026-03-25  (Round 2)

### Fixed — Round 2 (static analysis review)

#### HIGH severity

**[turboquant_corrected.py] `TurboQuantCache` fallback `needed_bits` was wrong**
- The `codebooks is None` branch used `{2,3,4}` for 2.5-bit and `{3,4,5}` for 3.5-bit.
- 2.5-bit requires `codebooks[1]` (regular sub-quantiser: `b_reg=2 → MSE stage b-1=1`).
- 3.5-bit requires `{2,3,4}` not `{3,4,5}` (bit-5 codebooks were never needed).
- Fixed to load `{1,2,3,4}` unconditionally so both modes are always covered.

**[app/engine.py] `_ensure_codebooks` caused `KeyError` on any 2.5-bit request**
- `_codebooks_25` was built from `{2,3}`, missing key `1`.
- `TurboQuantProd` for `b_reg=2` calls `codebooks[max(b-1,1)] = codebooks[1]` → `KeyError`.
- Fixed: load `{1,2,3,4}`, build `_codebooks_25 = {1,2,3}`, `_codebooks_35 = {2,3,4}`.
- Added docstring explaining the required bit-width derivation for each mode.

#### MEDIUM severity

**[app/engine.py] `generate_stream` lacked the generation lock**
- Concurrent streaming and blocking requests could access the model simultaneously,
  risking OOM and undefined behaviour from parallel `model.generate()` calls.
- Fixed: `generate_stream` now acquires `self._lock` for its full duration, delegating
  to a new `_generate_stream_inner` method (same pattern as `generate → _generate_inner`).

**[app/engine.py] `generate_stream` missing `top_p` and `stop` parameters**
- Streaming and non-streaming paths had different generation behaviour for the same request.
- Fixed: `generate_stream` signature now includes `top_p` and `stop`; both are
  forwarded to `model.generate()` identically to the blocking path.

**[app/server.py] `x_turboquant` always reported `config.default_bits`, not actual bits used**
- Clients using `kv_bits` override could not determine which compression mode ran.
- Fixed: `_make_chat_response` now accepts `bits: float` parameter; call site passes
  the resolved `bits` value. `x_turboquant.kv_bits` and `kv_compression_ratio` reflect
  the actual mode used for each request.

**[app/server.py] `_chat_to_prompt` used incorrect Llama-style manual template**
- Llama 3.1 Instruct uses a different chat format than the `<|system|>/<|user|>` template.
- Fixed: function now calls `tokenizer.apply_chat_template()` when available, which
  produces the correct format for any model that ships a template. Falls back to
  manual formatting for tokenizers without one.

#### LOW severity

**[app/server.py] `_resolve_bits` strict float equality caused spurious 400 errors**
- JSON float serialisation can produce `3.4999999` or `3.5000001` for `3.5`.
- Fixed: `round(requested, 1)` applied before comparison.

**[app/server.py] `list_models` hard-coded `COMPRESSION_RATIOS.get(3.5)`**
- Reported wrong ratio when server default was 2.5-bit.
- Fixed: uses `COMPRESSION_RATIOS.get(default_bits)` where `default_bits = config.default_bits`.

**[app/server.py] SSE error format was not OpenAI-compatible**
- `data: [ERROR] <message>` is not parseable by standard OpenAI clients.
- Fixed: errors are now emitted as proper JSON chunks with
  `{"error": {"message": "...", "type": "server_error"}}` in the chunk body.

**[turboquant_corrected.py] Dead `make_hook` closure in `calibrate_outlier_channels`**
- An empty `make_hook` function that did nothing was defined inside the hook-registration
  loop before `make_kv_hook`. It created confusion about which hook was actually registered.
- Removed entirely. Added comment explaining why only K projections are hooked.

**[turboquant_corrected.py] `build_needle_prompt` accepted `tokenizer` and used it never**
- `tokenizer` was a required parameter that was silently ignored, misleading callers.
- Removed from signature. Added word-count trimming using the `target_tokens` budget
  (approximated at 1.3 words/token) so the function now actually uses that parameter.
- Updated the single call site in `main()` accordingly.

**[turboquant_corrected.py] `main()` `needed_bits` for 2.5-bit was `(2,3)` not `(1,2,3)`**
- Same root cause as the engine bug — missing bit-1 codebook for the 2.5-bit path.
- Fixed to `(1,2,3)` for 2.5-bit, `(2,3,4)` for 3.5-bit.

---

## [1.0.0] — 2026-03-24

### Fixed — Round 1 (implementation bugs vs paper)

**[turboquant_corrected.py] QJL dequantisation scale error (mathematical)**
- Reference used `sqrt(π/(2d))`. Paper Definition 1 specifies `sqrt(π/2)/d`.
- Error factor: `sqrt(d) ≈ 11.31` at `d=128`. Invalidated unbiasedness guarantee.
- Fixed to `math.sqrt(math.pi / 2.0) / d`.

**[turboquant_corrected.py] `TurboQuantProd` initialised with wrong sub-dimension**
- Both `q_out` and `q_reg` were created with `d=head_dim=128`.
- Outlier quantiser input is `n_outliers=32`-dimensional; rotation matrix was 128×128.
- Fixed: `q_out` with `d=n_outliers`, `q_reg` with `d=n_regular`.

**[turboquant_corrected.py] All heads dequantised using head-0 quantiser**
- `__getitem__` used `self.quantizers[0]` for every head.
- Fixed to `self._quantizers[layer_idx][h]` per head.

**[turboquant_corrected.py] `Cache.update()` returned `self` instead of `(k, v)`**
- HuggingFace attention mechanism calls `update()` and immediately uses the return value
  as tensors for attention computation.
- Fixed to return `(k_full, v_full)` from `_get_full_kv()`.

**[turboquant_corrected.py] Outlier channels recomputed per batch**
- `torch.topk` on current-batch magnitudes caused different channel splits across
  sequence positions, making quant and dequant use inconsistent indices.
- Fixed: `calibrate_outlier_channels()` runs once at startup; indices registered as buffers.

**[turboquant_corrected.py] Lloyd-Max codebooks recomputed at every instantiation**
- 32 heads × 100 iterations × quad() integrations = ~1.6M Python numerical integrations
  before the first token.
- Fixed: `precompute_and_save_codebooks()` / `load_codebooks()` pattern.
