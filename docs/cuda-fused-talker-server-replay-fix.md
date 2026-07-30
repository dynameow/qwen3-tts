# Fix: fused CUDA/Metal Talker replays the previous request on the server

## Symptom

With `QWEN_CUDA_FUSED_TALKER=1 --backend cuda` (or `QWEN_METAL_FUSED_TALKER=1`)
running the HTTP server, the **second** `/v1/tts` request returns the audio for the
**first** request's text instead of the new text.

```
curl ... -d '{"text":"Hello, how are you today?"}'   # -> "Hello how are you to day"
curl ... -d '{"text":"Second message"}'               # -> "hello how are you today" (WRONG)
```

## Root cause

The default `--serve` (single-context) path calls `qwen_tts_generate`, which uses the
**delta-prefill** optimization (`qwen_tts.c`, ~line 1328). Consecutive requests that
share the same speaker/language reuse the role+codec prefix: only the *new* text tokens
are re-stepped (`delta_start > 0`), and the matching prefix is not re-prefilled.

In the **fused GPU Talker**, `qwen_talker_step` (`qwen_tts_talker.c:~522`) delegates to
`qwen_cuda_talker_step` / `qwen_metal_talker_step`. The fused step builds the **device**
KV cache directly and deliberately skips the host `kv_cache_k/v` (and never updates the
host `ctx->dec_x`). So:

- After request 1, the host KV for the text tokens stays **stale** (request 1's data).
- The delta-prefill path re-stepped the new tokens on the GPU, so the **device** KV was
  actually correct (prefix persisted on the device from request 1 + new tokens stepped).
- But `qwen_cuda_talker_upload_kv` (`qwen_tts.c:~1397`) was called **unconditionally**
  and copied `ctx->kv_len` entries from the **stale host KV** into the device cache,
  overwriting the freshly-built device KV with request 1's prompt. The model then
  attended to the old prompt and replayed it.

A secondary issue: the fused step also never refreshed `ctx->dec_x`, so the initial
`last_hidden` (frame 0) derived from it would use a stale residual from the prior
request (a first-frame artifact in the delta path).

## Fix

1. **`qwen_tts.c` (CUDA + Metal blocks, ~line 1397):** only upload host→device KV when
   the *full* CPU-batched prefill ran (`delta_start == 0`). In the delta path the device
   KV is already correct and must **not** be clobbered by the stale host cache.

2. **`qwen_tts_cuda_talker.cu` / `qwen_tts_talker.c`:** added
   `qwen_cuda_talker_get_dec_x()` and call it after each fused step so `ctx->dec_x` is
   kept in sync with the last stepped token.

3. **`qwen_tts_metal.m` / `qwen_tts_talker.c`:** same `dec_x` refresh for the Metal
   fused path (`qwen_metal_talker_get_dec_x`).

The full-prefill path (e.g. a request with a different speaker/language) is unchanged
and remains correct, because there the host KV is freshly populated by the CPU-batched
prefill and the upload is still required.

## Why the device KV is correct in the delta path

- The device KV buffers (`kcache`/`vcache`) live in the persistent fused state and are
  never cleared between requests.
- The matched prefix `[0, delta_start)` is byte-identical between requests, so its device
  KV from request 1 is still valid.
- Tokens `[delta_start, prefill_len)` are stepped through the GPU, writing the device KV
  directly.
- During decode, attention reads `[0, pos]`; each decode step writes its own position
  before attention, so stale entries beyond the current frontier are never read.

## Build / verify

```
make cuda
QWEN_CUDA_FUSED_TALKER=1 ./qwen_tts -d qwen3-tts-1.7b-base \
    --load-voice ../kanade.qvoice --icl-only --backend cuda --serve 8089
```

Then send two different texts; the second must speak the new text, not replay the first.
