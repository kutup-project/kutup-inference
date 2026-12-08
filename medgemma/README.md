# medgemma: MedGemma-27B-IT MXFP4 on AMD Radeon AI PRO R9700 (`gfx1201`)

Serves [`kutup-project/medgemma-27b-it-Quark-AWQ-MXFP4`](https://huggingface.co/kutup-project/medgemma-27b-it-Quark-AWQ-MXFP4) (`17.3 GB` vs `52 GB` BF16) on one or two Radeon AI PRO R9700 (`gfx1201`) cards with native `radiance_mxfp4_fp8.so` (`248/248` linear layers, `0` AITER fallbacks) and `r4d.so` P2P-BAR all-reduce.

## Serve

```bash
hf download kutup-project/medgemma-27b-it-Quark-AWQ-MXFP4 \
  --local-dir ~/models/medgemma-27b-it-Quark-AWQ-MXFP4

./medgemma/serve.sh            # 2× R9700 (TP=2), 128K context, port 8080
GPUS=0 ./medgemma/serve.sh     # 1× R9700 (TP=1), 32K context, port 8080
```

Exposes both **OpenAI** (`/v1/chat/completions`) and **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`) APIs on port `8080`:

```bash
curl http://localhost:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"medgemma-27b-it","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'
```

## Verified Results (Radeon AI PRO R9700, `gfx1201`, BF16 KV cache)

| Hardware | Weights / GPU | Context | KV Pool | Cold Prefill (8.2K) | Cached TTFT | Decode (1 stream) | 8 Concurrent Streams | Image Input |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **2× R9700 (TP=2)** | `8.53 GiB` | `131,072` | **`232,700 tok`** (`16.7 GiB`/GPU) | **`2,944 tok/s`** (`2.78s`) | **`0.07s`** | **`36.7 tok/s`** (`10×` vs stock `3.66`) | **`275.6 tok/s`** (`34.5`/stream, `95 ms` TTFT) | **PASS** |
| **1× R9700 (TP=1)** | `16.67 GiB` | `32,768` | **`43,722 tok`** (`9.86 GiB`) | **`2,226 tok/s`** (`3.68s`) | **`0.13s`** | **`17.4 tok/s`** (`4.75×` vs stock `3.66`) | — | **PASS** |

> **Note:** Uses exact BF16 KV cache (`--kv-cache-dtype auto`) and clean `RADIANCE_MXFP4_W4A8=1` + `DECODE_MAX_M=64` + `WPERM=1` (without Qwen4-specific flags like `DECODE_NT` / `EPIFAST` / `SKIP_ACT_QDQ`). MedGemma is governed by Google's [Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms).
