# muse-glimmer: Muse-Glimmer-1.5-30B MXFP4 on AMD Radeon AI PRO R9700 (`gfx1201`)

Serves Meta's **Muse-Glimmer-1.5-30B** (dense 29.8B, Apache 2.0, 1M context, multimodal text+image, `reasoning_effort`, ATEM tool calling) using Kutup's AMD Quark quantizations on one or two Radeon AI PRO R9700 (`gfx1201`) cards with `vllm/vllm-openai-rocm:v0.36.0`, native `radiance_mxfp4_fp8.so` (`281/281` target + drafter linear layers, `0` AITER fallbacks), fused 52-layer `SiluMulQuant`, Radiance's 2-bit Draft/Verify LM head (`0.18 GiB/rank`, lossless exact top-128 rerank), and `r4d.so` 6-bit quantized P2P-BAR all-reduce.

## Checkpoints
- **Recommended target (default):** [`kutup-project/Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4`](https://huggingface.co/kutup-project/Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4) (`21.7 GiB`, AWQ-smoothed OCP MXFP4 across all 52 language layers; BF16 vision tower + `lm_head`)
- **FP8 Attention variant:** [`kutup-project/Muse-Glimmer-1.5-30B-Quark-MXFP4-FP8Attn`](https://huggingface.co/kutup-project/Muse-Glimmer-1.5-30B-Quark-MXFP4-FP8Attn) (`23.0 GiB`, MXFP4 MLP + FP8 E4M3 Attention)
- **DFlash-2 Speculative Drafter (default for TP=1 & TP=2):** [`kutup-project/Muse-Glimmer-1.5-30B-assistant-MXFP4`](https://huggingface.co/kutup-project/Muse-Glimmer-1.5-30B-assistant-MXFP4) (`1.7 GiB`, 36 linear layers in OCP MXFP4; conv/candidate-selector/codebooks preserved in BF16) — or [`kutup-project/Muse-Glimmer-1.5-30B-assistant-FP8`](https://huggingface.co/kutup-project/Muse-Glimmer-1.5-30B-assistant-FP8) (`3.0 GiB`, FP8 E4M3)

## Serve

### One-command Docker Run (recommended, no repo clone)

Uses our pre-baked public GHCR image (`ghcr.io/kutup-project/kutup-inference-rocm:v0.36.0-gfx1201`) with all 6 native `gfx1201` HIP kernels + vLLM `v0.36.0` overlay compiled in. Checkpoints pull automatically from Hugging Face into `~/.cache/huggingface`.

```bash
# 2× Radeon AI PRO R9700 (TP=2, full 1M ctx, 2.65M VRAM FP8 KV + DFlash-2 MXFP4 K=7)
docker run -d --name kutup-muse \
  --privileged --ipc=host --network=host --shm-size=16g \
  --device=/dev/kfd --device=/dev/dri \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e ROCR_VISIBLE_DEVICES=0,1 \
  -e RADIANCE_EMBED_HOST=1 -e RADIANCE_DYNAMIC_WIDTH=1 \
  ghcr.io/kutup-project/kutup-inference-rocm:v0.36.0-gfx1201 \
  vllm serve kutup-project/Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4 \
    --served-model-name Muse-Glimmer-1.5-30B \
    --host 0.0.0.0 --port 8080 \
    --tensor-parallel-size 2 --gpu-memory-utilization 0.80 \
    --kv-cache-memory-bytes 9750000000 --kv-cache-dtype fp8 \
    --max-num-seqs 8 --max-num-batched-tokens 8192 \
    --enable-prefix-caching --limit-mm-per-prompt '{"image":2,"video":0}' \
    --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer \
    --speculative-config '{"method":"dflash","model":"kutup-project/Muse-Glimmer-1.5-30B-assistant-MXFP4","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","attention_backend":"TRITON_ATTN","draft_sample_method":"greedy"}'
```

> Add `--kv-offloading-backend native --kv-offloading-size 20` for **~8.1M total FP8 KV** (`+40 GB` DDR5 RAM across `TP=2`). Interactive hardware & RAM offload generator: **[inference.kutup.dev/recipes/muse-glimmer-1.5-30b-mxfp4](https://inference.kutup.dev/recipes/muse-glimmer-1.5-30b-mxfp4/)**.

### From repo (`serve.sh`)

```bash
hf download kutup-project/Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4 \
  --local-dir ~/models/Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4
hf download kutup-project/Muse-Glimmer-1.5-30B-assistant-MXFP4 \
  --local-dir ~/models/Muse-Glimmer-1.5-30B-assistant-MXFP4

./muse-glimmer/serve.sh                                                   # 2× R9700 (TP=2), full 1M ctx, DFlash-2 MXFP4 (K=7)
GPUS=0 ./muse-glimmer/serve.sh                                            # 1× R9700 (TP=1), 128K ctx, DFlash-2 MXFP4 (K=7) + host embed_tokens
GPUS=0 DRAFTER= ./muse-glimmer/serve.sh                                   # 1× R9700 (TP=1), 128K ctx, no drafter (265K KV)
MODEL=Muse-Glimmer-1.5-30B-Quark-MXFP4-FP8Attn ./muse-glimmer/serve.sh    # FP8 attention variant on 2× R9700
```

## Verified Results (Radeon AI PRO R9700, `gfx1201`)

| Hardware | Checkpoint | Drafter & KV | Weights / GPU | Context | KV Pool (VRAM) | Cold Prefill (7.3K–8.5K) | Short/Cached TTFT | Decode (1 stream, T=0) | 8 Concurrent | Vision & Tools |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **2× R9700 (TP=2)** | `Quark-AWQ-MXFP4` | `assistant-MXFP4` (K=7) + **FP8 KV** + `EMBED_HOST=1` | `12.1 GiB` | `1,048,576` | **`2,653,671 tok`** (`2.53× @ 1M`, `9.75G/GPU`) | **`2,905 tok/s`** (`2.52s`) | **`0.13s`** | **`124.7 tok/s`** | **`428.9 tok/s`** (`53.6`/stream) | **PASS** |
| **2× R9700 (TP=2)** | `Quark-AWQ-MXFP4` | `assistant-MXFP4` (K=7) + BF16 KV (`KV_DTYPE=auto`) | `13.4 GiB` | `1,048,576` | **`1,390,188 tok`** (`1.33× @ 1M`) | **`2,967 tok/s`** (`2.47s`) | **`0.12s`** | **`114.9 tok/s`** | **`404.9 tok/s`** (`50.6`/stream) | **PASS** |
| **1× R9700 (TP=1)** | `Quark-AWQ-MXFP4` | `assistant-MXFP4` (K=7) + BF16 KV + `EMBED_HOST=1` | `20.9 GiB` | `131,072` | **`156,503 tok`** (`1.19× @ 128K`) | **`2,070 tok/s`** (`3.53s`) | **`0.23s`** | **`44.0 tok/s`** | **`135.5 tok/s`** (`16.9`/stream) | **PASS** |
| **1× R9700 (TP=1)** | `Quark-AWQ-MXFP4` | None (`DRAFTER=`) + BF16 KV | `21.71 GiB` | `131,072` | **`265,147 tok`** (`2.02× @ 128K`) | **`2,677 tok/s`** (`3.20s`) | **`0.28s`** | **`16.0 tok/s`** | — | **PASS** |
| **1× R9700 (TP=1)** | `Quark-MXFP4-FP8Attn` | None (`DRAFTER=`) + BF16 KV | `22.99 GiB` | `65,536` | **`153,076 tok`** (`2.34× @ 64K`) | **`1,975 tok/s`** (`4.34s`) | — | **`15.4 tok/s`** | — | **PASS** |

### Optimization breakdown (`2× R9700`, `TP=2`)
- Stock Radiance MXFP4 + DFlash-2 FP8 (`K=15`, BF16 `lm_head`, BF16 KV): `56.9 tok/s` 1-stream / `172.6 tok/s` 8× / `1,454 tok/s` prefill
- + `RADIANCE_FAST_DRAFT=1` + `RADIANCE_VERIFY_HEAD=1` (`int2` 202K vocab head, `0.18 GiB/rank`, exact rerank): **`101.0 tok/s`** 1-stream (+78%) / `201.1 tok/s` 8×
- + `RADIANCE_DYNAMIC_WIDTH=1` + `RADIANCE_BUSY_PREFILL_MIN_TOKENS=3328`: **`101.0 tok/s`** 1-stream / **`337.0 tok/s`** 8× (+95%)
- + `SPEC_K=7` + `Muse-Glimmer-1.5-30B-assistant-MXFP4` (`281/281` native MXFP4): **`114.1 tok/s`** 1-stream / **`407.5 tok/s`** 8×
- + `RADIANCE_AR_MAX_KB=114688` (keeps 8192-tok × 6656 `106.5 MB` prefill chunks on R4D WHT6 instead of NCCL) + `DECODE_BK=128` + `RERANK=128`: **`114.9 tok/s`** 1-stream (**2.02×**) / **`404.9 tok/s`** 8× (**2.35×**) / **`2,967 tok/s`** prefill (**2.04×**)
- + `KV_DTYPE=fp8` + `RADIANCE_EMBED_HOST=1` (`1.25 GiB/GPU` freed bit-exact to DDR5 RAM): **`124.7 tok/s`** 1-stream (**2.19×**) / **`428.9 tok/s`** 8× (**2.48×**) / **`2,905 tok/s`** prefill / **`2,653,671` KV tokens (`2.53× @ 1M`)** (verified on 25K NIAH, arithmetic, and tool calling; pass `KV_DTYPE=auto` for BF16 KV)

> **Notes:**
> - `muse-glimmer/serve.sh` loads `muse-glimmer/radiance.env` and enables `--reasoning-parser muse_glimmer` and `--enable-auto-tool-choice --tool-call-parser muse_glimmer` by default.
> - On `TP=1`, `RADIANCE_EMBED_HOST=1` is enabled automatically, moving the `2.50 GiB` BF16 `embed_tokens` table to pinned host RAM (bit-exact PCIe gather at `22 GB/s`) so `AWQ-MXFP4` + `assistant-MXFP4` + `156.5K` KV cache fit on a single 32 GB R9700 (`16.0 → 44.0 tok/s`).
> - `VIDEO=0` (`--limit-mm-per-prompt '{"video":0}'`) is set by default on vLLM `v0.36.0` to avoid the 76,800-token unchunked dummy video profiling spike while keeping full image vision + text enabled.
> - Recommended sampling: `temperature=1.0`, `top_p=0.95`, `top_k=64`, `chat_template_kwargs: {"reasoning_effort": "high"}` (or `"low"` / `"medium"` / `"xhigh"`).
