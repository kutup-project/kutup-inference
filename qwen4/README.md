# qwen4: Radiance gfx1201 overlay for Qwen4-35B-A3B MXFP4 + DFlash2

Full Radiance `gfx1201` (dual Radeon AI PRO R9700, TP=2) overlay on top of
`vllm/vllm-openai-rocm:qwen4` (`v0.35.0.dev0`, commit `683f0b06219e`), following the same
architecture as `../vnext/` while keeping `../vnext/` untouched on `v0.34.0` for DaisyRose-27B.

## Recommended Checkpoints (Hugging Face)

- **Target (recommended, ~44.4 GB):** [`kutup-project/Qwen4-35B-A3B-Quark-MXFP4-FP8Attn-FP8PLE`](https://huggingface.co/kutup-project/Qwen4-35B-A3B-Quark-MXFP4-FP8Attn-FP8PLE) — OCP MXFP4 MoE + Quark per-channel FP8 attention projections (130 GDN+QSA linears) + calibrated FP8 QSA KV scales + native FP8 PLE (`~19 GiB` pinned host RAM/worker instead of ~40 GB).
- **Draft (recommended, ~534 MB):** [`kutup-project/Qwen4-35B-A3B-Dflash2-FP8`](https://huggingface.co/kutup-project/Qwen4-35B-A3B-Dflash2-FP8) (`K=7`, Quark per-channel FP8 weights, BF16 conv/selector/KV cache).
- **BF16-Attention / BF16-PLE fallback (stock vLLM compatible):** [`kutup-project/Qwen4-35B-A3B-Quark-MXFP4`](https://huggingface.co/kutup-project/Qwen4-35B-A3B-Quark-MXFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`MODEL=Qwen4-35B-A3B-Quark-MXFP4 DRAFTER=Qwen4-35B-A3B-Dflash2 ./serve.sh`).

## Native `gfx1201` HIP Kernels & Overlay

Built automatically once per image into `~/.cache/radiance-qwen4/<key>/build`:

1. **`radiance_mxfp4_moe.so`** (`../radiance_mxfp4_moe.hip`):
   - Native `gfx1201` fused MXFP4 W4A16 decode MoE (`M <= 64`) + W4A8 FP8-WMMA prefill MoE (`M > 64`).
   - Measured **5.0× faster** than vLLM's emulation MoE at `M=8` (`768 µs → 153 µs/layer`, saving **~12.9 ms/step**).
2. **`radiance_qwen4_hc.so`** (`../radiance_qwen4_hc.hip`):
   - Native `gfx1201` BF16-WMMA fused HyperConnection decode (`M <= 16`, **2.05×–2.66× faster**, saving **~2.8 ms/step**) + native prefill `combine_norm` (`1.82×` faster than Triton, `512–568 GB/s`) + fused `silu_split_inj` + `hc_up_gate_mix`.
3. **`radiance_qsa.so`** (`../radiance_qsa.hip`):
   - Native `gfx1201` exact BF16-WMMA QSA sparse paged attention (`7.92×` faster prefill, `2.9×` faster decode; supports calibrated non-unit FP8 `k_scale` / `v_scale` with zero inner-loop cost).
   - Native `gfx1201` FP8-WMMA QSA indexer scorer (`qsa_paged_mqa_logits`, `7.3×–33×` faster than AITER at decode / medium-M, `100.00%` top-512 overlap).
4. **`radiance_fp8_gemm.so`** (`../radiance_fp8_gemm.hip`):
   - Native `gfx1201` small-M (`M <= 64`) row-wise FP8 `W8A16` decode GEMM (`0` spills, `16 waves/SIMD`, exact BF16 activations × FP8 weights up to `560 GB/s`, **`1.6×–1.87×` faster than cold-cache BF16** and **`3.5×–4.6×` faster than stock vLLM FP8**).
5. **`r4d.so`** (`libr4d` `b9e42ab` + `r4d_radiance_extras_rx9.patch`):
   - One-shot P2P-BAR all-reduce (`ar_oneshot_2rank_exact` + 6-bit WHT `ar_oneshot_2rank_wht6`), replacing `PYNCCL` on all 80 all-reduces/step.
   - Fused `gfx1201` GatedDeltaNet (`gdn_chunk_scan`, `gdn_conv_prep/update`, `gdn_kkt_solve`, `gdn_recurrent_update`, `gdn_fused_update`, `gdn_gated_rmsnorm`) for all 30 `linear_attention` layers.
6. **`radiance_mxfp4_fp8.so`** + **`radiance_verifyhead` / `radiance_drafthead`**:
   - W4A8 FP8-WMMA GEMM + decode kernel (`WPERM=1`) for dense MXFP4 linears, plus int2 `lm_head` + top-80 exact rerank for DFlash2.
7. **`gfx1201` vLLM C++/HIP extensions** + **Qwen4 DFlash2 / QSA / FP8 overlay patches** (verified via `verify_overlay.py`).

## Serve

```bash
./serve.sh                                                      # Recommended: FP8Attn + Dflash2-FP8 (K=7), FP16 GDN SSM, TP=2, port 8080
KV_MEM=15500000000 CHUNK=4096 ./serve.sh                        # Max KV pool on 2x32 GB R9700 (2.34M tokens, 8.94x @ 262K, 1216-tok blocks)
MAMBA_SSM_DTYPE=float32 ./serve.sh                              # Revert GDN SSM state to FP32 (2240-tok blocks)
MODEL=Qwen4-35B-A3B-Quark-MXFP4 DRAFTER=Qwen4-35B-A3B-Dflash2 ./serve.sh  # BF16-Attn + BF16 DFlash2
DRAFTER=mtp ./serve.sh                                          # Native Qwen4 MTP-3 instead of DFlash2
DRAFTER= ./serve.sh                                             # No speculative decoding
GPUS=0 ./serve.sh                                               # Single R9700 (TP=1)
PREPARE_ONLY=1 DETACH=0 ./serve.sh                              # Build kernels + apply & verify overlay only
```

## API Endpoints (OpenAI + Anthropic Messages)

`vllm/vllm-openai-rocm:qwen4` (`v0.35.0.dev0`) serves both **OpenAI-compatible** (`/v1/chat/completions`) and **Anthropic Messages API** (`/v1/messages`, `/v1/messages/count_tokens`) endpoints on the same port (`8080`):

```bash
# Anthropic Messages API (works with Anthropic SDK & Claude Code)
curl http://localhost:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"Qwen4-35B-A3B","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'

# Claude Code against local Qwen4
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_API_KEY=none claude --model Qwen4-35B-A3B
```

## Verified Results (2× Radeon AI PRO R9700, PCIe Gen5 x8, TP=2)

Validation: `functest.py` **`ALL PASS`** (tools, vision, JSON schema, reasoning, thinking-off), `cachecorrect.py` **`3/3 PASS`** at 11.8K tokens, and **3/3 exact needle retrieval** at 50K, 118K, and 208K tokens.

### Short-Context Decode (`specdec_compare.py`, 18 prompts)

| Setup | Spec Decode | KV Pool | Step Time | T=0 Mean tok/s (AL) | T=1 Mean tok/s (AL) |
|---|---|---:|---:|---:|---:|
| Official vLLM `qwen4` (stock, `PYNCCL`, FLA GDN, emulation MoE) | MTP-3 (`K=3`) | 1.57M | ~37.9 ms | 67.5 *(2.56)* | — |
| `qwen4/` + `r4d` + `mxfp4_moe` + `qwen4_hc` (BF16-Attn) | BF16 DFlash2 (`K=7`) | 1.27M | ~15.7 ms | 190.2 *(3.49)* | 160.9 *(3.08)* |
| `qwen4/` + `radiance_qsa` (attn + indexer) + prefill HC (BF16-Attn) | BF16 DFlash2 (`K=7`) | 1.32M | ~15.3 ms | 207.9 *(3.50)* | 177.2 *(3.16)* |
| **Recommended: `FP8Attn` + Calibrated KV + `radiance_fp8_gemm.so`** | **`Dflash2-FP8` (`K=7`)** | **1.44M** *(2.34M w/ `KV_MEM`)* | **~13.8 ms** | **221.5 *(3.34)*** | **192.1 *(3.06)*** |
| `vnext/` (DaisyRose-27B MXFP4, `vnext/RESULTS.md`) | DFlash2 (`K=7`) | 0.84M | ~24.7 ms | 171.3 *(4.17)* | 157.6 *(~4.0)* |

### Category Breakdown (Recommended `FP8Attn` + `Dflash2-FP8`)

| Category | T=0 tok/s | T=0 AL | T=1.0 (`top_p=0.95, top_k=20`) tok/s | T=1.0 AL |
|---|---:|---:|---:|---:|
| **Math** | **387.6** | **5.52** | **326.9** | **4.88** |
| **Code** | **264.6** | **3.61** | **252.5** | **3.67** |
| **Agent** | **204.9** | **2.79** | **172.4** | **2.48** |
| **Chat** | **183.6** | **2.48** | **155.9** | **2.23** |
| **Turkish** | **171.4** | **2.29** | **144.9** | **2.06** |
| **Overall mean** | **221.5** | **3.34** | **192.1** | **3.06** |

### Long-Context Prefill, Prefix Cache & Decode (Recommended `FP8Attn` + `Dflash2-FP8`)

| Context | Cold TTFT (Throughput) | Cached TTFT | Decode Step Latency | Needle Retrieval |
|---|---:|---:|---:|:---:|
| **50K** (`49,756` tok) | **`3.80s`** (`13,082 tok/s`) | **`0.11s`** (`437K tok/s`) | **`13.79–13.86 ms/step`** | **PASS** |
| **118K** (`120,221` tok) | **`9.35s`** (`12,855 tok/s`) | **`0.20s`** (`610K tok/s`) | **`14.19–14.29 ms/step`** | **PASS** |
| **208K** (`208,484` tok) | **`14.76s`** (`~12.5K tok/s` uncached) | **`0.14s`** (`1.44M tok/s`) | **`14.42–14.54 ms/step`** | **PASS** |

### Multi-Request Concurrency (2× R9700, `FP8Attn-FP8PLE` + `Dflash2-FP8`, 256 out tok/req)

| Concurrent Requests | Aggregate tok/s | Mean per-stream tok/s | Mean TTFT |
|---:|---:|---:|---:|
| **1** | **199.7** | **199.7** | **74 ms** |
| **2** | **261.3** | **160.5** | **95 ms** |
| **4** | **282.6** | **100.3** | **94 ms** |
| **8** | **563.8** | **92.0** | **116 ms** |

## Single-Card (TP=1) + FP8 PLE (`~19 GiB` Host RAM, 200K Context)

Qwen4's CPU-offloaded PLE n-gram table (`128` shards) takes ~40 GB of host RAM in BF16. To run on a **single R9700 (32 GB VRAM)** and **≤34 GB host RAM** (e.g. a 48 GB host) with 200K context and image input enabled:

1. **Quantize the PLE table to FP8 (`float8_e4m3fn`, single global scale)** using `ple_to_fp8.py` (reflink-copies untouched shards, ~65 GB → 43 GB on disk, ~40 GB → ~19 GiB in host RAM):
   ```bash
   python3 ple_to_fp8.py /path/to/Qwen4-35B-A3B-Quark-MXFP4 /path/to/Qwen4-35B-A3B-Quark-MXFP4-PLEfp8
   ```
   `radiance.env` sets `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:1024` so PyTorch pins the exact ~19 GiB instead of rounding up to 32 GiB.
2. *(Optional)* Extract the 4 `gfx1201` vLLM `_C*.so` files from `vllm/vllm-openai-rocm:<TAG>` without pulling the full nightly Docker image:
   ```bash
   ./fetch_so.sh nightly ~/.cache/radiance-qwen4/gfx1201-so
   ```
3. **Launch on 1× R9700 (`TP=1`)** with `./serve-tp1.sh`:
   ```bash
   MODELS=/path/to/models WAIT=1 ./serve-tp1.sh
   ```
   Key TP=1 defaults: `MAXLEN=204800`, `MAXSEQS=1`, `CHUNK=2048`, `GPU_UTIL=0.95`, `KV_MEM_GIB=3.1` (bypasses ROCm's 3 GiB `KV_CACHE_MARGIN_FLOOR_BYTES` floor), `VIDEO=0`, `IMG_MAX_PIXELS=4194304`, `--memory=34g`.

### Verified Results (1× Radeon AI PRO R9700, TP=1, `FP8Attn-FP8PLE` + `Dflash2-FP8`, 200K ctx, Images On)

Memory: **21.76 GiB** weights (target + DFlash2-FP8) + **3.1 GiB** KV (**249,029 tokens**, `1,216`-tok blocks) + **0.59 GiB** HIP graphs; **~25.4 GiB** total container RAM (under 34 GB cap). Prefill (34.4K prompt): **`8,484 tok/s`** cold (`4.06s`), **`0.11s`** cached (`328K tok/s`). `functest.py` **`ALL PASS`**.

| Category | T=0 tok/s | T=0 AL | T=1.0 tok/s | T=1.0 AL |
|---|---:|---:|---:|---:|
| **Math** | **317.5** | **5.53** | **297.1** | **5.42** |
| **Code** | **232.3** | **3.90** | **202.5** | **3.62** |
| **Agent** | **164.4** | **2.75** | **144.3** | **2.53** |
| **Chat** | **145.4** | **2.42** | **127.5** | **2.23** |
| **Turkish** | **130.5** | **2.15** | **117.5** | **2.04** |
| **Overall mean** | **177.7** | **3.35** | **158.5** | **3.17** |

*(BF16-Attn + BF16-DFlash2 + FP32 SSM baseline from PR #1: `142.3 tok/s` T=0 / `128.7 tok/s` T=1, `215,578` KV tokens.)*

## Reproduction Tools (`qwen4/tools/`)

- `calibrate_qsa_kv.py` / `calibrate_qsa_kv_ext.py` — calibrates post-RoPE FP8 `k_scale`/`v_scale` across all 10 QSA layers.
- `quantize_qwen4_fp8_attn.py` — builds `Qwen4-35B-A3B-Quark-MXFP4-FP8Attn` (hardlinks unchanged shards).
- `quantize_dflash2_fp8.py` — builds `Qwen4-35B-A3B-Dflash2-FP8`.
- `../ple_to_fp8.py` — quantizes the 128 CPU-offloaded BF16 PLE n-gram shards to FP8 (`~65 GB → 43 GB`).
