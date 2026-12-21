# muse-glimmer: Muse-Glimmer-1.5-30B MXFP4 on AMD Radeon AI PRO R9700 (`gfx1201`)

Serves Meta's **Muse-Glimmer-1.5-30B** (dense 29.8B, Apache 2.0, 1M context, multimodal text+image, `reasoning_effort`, ATEM tool calling) using Kutup's AMD Quark quantizations on one or two Radeon AI PRO R9700 (`gfx1201`) cards with `vllm/vllm-openai-rocm:v0.35.0`, native `radiance_mxfp4_fp8.so` (`260/260` linear layers, `0` AITER fallbacks), `radiance_fp8_gemm.so`, and `r4d.so` P2P-BAR all-reduce.

## Checkpoints
- **Recommended (default):** [`kutup-project/Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4`](https://huggingface.co/kutup-project/Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4) (`21.7 GiB`, AWQ-smoothed OCP MXFP4 across all 52 language layers; BF16 vision tower + `lm_head`)
- **FP8 Attention variant:** [`kutup-project/Muse-Glimmer-1.5-30B-Quark-MXFP4-FP8Attn`](https://huggingface.co/kutup-project/Muse-Glimmer-1.5-30B-Quark-MXFP4-FP8Attn) (`23.0 GiB`, MXFP4 MLP + FP8 E4M3 Attention)
- **DFlash-2 Speculative Drafter (TP=2 default):** [`kutup-project/Muse-Glimmer-1.5-30B-assistant-FP8`](https://huggingface.co/kutup-project/Muse-Glimmer-1.5-30B-assistant-FP8) (`3.0 GiB`, 36 linear layers in FP8; conv/candidate-selector/codebooks preserved in BF16) — or [`kutup-project/Muse-Glimmer-1.5-30B-assistant-MXFP4`](https://huggingface.co/kutup-project/Muse-Glimmer-1.5-30B-assistant-MXFP4) (`1.7 GiB`, OCP MXFP4)

## Serve

```bash
hf download kutup-project/Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4 \
  --local-dir ~/models/Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4
hf download kutup-project/Muse-Glimmer-1.5-30B-assistant-FP8 \
  --local-dir ~/models/Muse-Glimmer-1.5-30B-assistant-FP8

./muse-glimmer/serve.sh                                                   # 2× R9700 (TP=2), full 1M ctx, DFlash-2 FP8 (K=15)
GPUS=0 ./muse-glimmer/serve.sh                                            # 1× R9700 (TP=1), 128K ctx, no drafter
MODEL=Muse-Glimmer-1.5-30B-Quark-MXFP4-FP8Attn ./muse-glimmer/serve.sh    # FP8 attention variant on 2× R9700
```

## Verified Results (Radeon AI PRO R9700, `gfx1201`, BF16 KV cache)

| Hardware | Checkpoint | Drafter | Weights / GPU | Context | KV Pool (VRAM) | Cold Prefill (8.5K) | Cached TTFT | Decode (1 stream, T=0) | 8 Concurrent | Vision & Tools |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **2× R9700 (TP=2)** | `Quark-AWQ-MXFP4` | `assistant-FP8` (DFlash-2 K=15) | `14.02 GiB` | `1,048,576` | **`1,390,188 tok`** (`1.33× @ 1M`) | **`1,466 tok/s`** (`5.84s`) | **`0.21s`** | **`60.0 tok/s`** | **`172.2 tok/s`** (`21.5`/stream) | **PASS** |
| **1× R9700 (TP=1)** | `Quark-AWQ-MXFP4` | None | `21.71 GiB` | `131,072` | **`265,147 tok`** (`2.02× @ 128K`) | **`2,677 tok/s`** (`3.20s`) | **`0.28s`** | **`16.0 tok/s`** | — | **PASS** |
| **1× R9700 (TP=1)** | `Quark-MXFP4-FP8Attn` | None | `22.99 GiB` | `65,536` | **`153,076 tok`** (`2.34× @ 64K`) | **`1,975 tok/s`** (`4.34s`) | — | **`15.4 tok/s`** | — | **PASS** |

> **Notes:**
> - `muse-glimmer/serve.sh` enables `--reasoning-parser muse_glimmer` and `--enable-auto-tool-choice --tool-call-parser muse_glimmer` by default.
> - `VIDEO=0` (`--limit-mm-per-prompt '{"video":0}'`) is set by default on vLLM `v0.35.0` to avoid the 76,800-token unchunked dummy video profiling spike while keeping full image vision + text enabled (set `VIDEO=1` once upstream chunked vision lands).
> - Recommended sampling: `temperature=1.0`, `top_p=0.95`, `top_k=64`, `chat_template_kwargs: {"reasoning_effort": "high"}` (or `"low"` / `"medium"` / `"xhigh"`).
