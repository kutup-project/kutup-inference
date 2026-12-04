# qwen4: Radiance gfx1201 overlay for Qwen4-35B-A3B MXFP4 + DFlash2

Full Radiance `gfx1201` (dual Radeon AI PRO R9700, TP=2) overlay on top of
`vllm/vllm-openai-rocm:qwen4` (`v0.35.0.dev0`, commit `683f0b06219e`), following the same
architecture as `../vnext/` while keeping `../vnext/` untouched on `v0.34.0` for DaisyRose-27B.

## Native `gfx1201` HIP Kernels & Overlay

Built automatically once per image into `~/.cache/radiance-qwen4/<key>/build`:

1. **`radiance_mxfp4_moe.so`** (`../radiance_mxfp4_moe.hip`):
   - Native `gfx1201` fused MXFP4 W4A16 MoE (`M <= 64`, BF16 activations × packed OCP MXFP4 weights).
   - Groups routed `(token, slot)` pairs in LDS, fuses `gate + up + SiLU(gate)*up` in Kernel 1 and `down_proj + topk_weights + fp32 scatter-add` in Kernel 2 with zero BF16 weight materialization and zero per-call allocations (100% CUDA-graph safe).
   - Measured **5.0× faster** than vLLM's emulation MoE at `M=8` (`768 µs → 153 µs/layer`, saving **~12.9 ms/step** end-to-end).
2. **`radiance_qwen4_hc.so`** (`../radiance_qwen4_hc.hip`):
   - Native `gfx1201` BF16-WMMA (`v_wmma_f32_16x16x16_bf16_w32_gfx12`) fused HyperConnection (`GatedResidual.combine_and_mix`, 81 calls/step, `M <= 16`).
   - Fuses `combine + grouped GemmaRMSNorm`, split-K WMMA `down+inject`, and 4-wave WMMA `up + _hc_silu + sigmoid(gate)*xn + stream mean` in LDS (eliminates materializing `[M, 8192]` gate tensors in VRAM).
   - Measured **2.05×–2.66× faster** (`74.5 µs → 36.4 µs/call` at `M=8`, bit-exact `err_out=0.00000`, saving **~2.8 ms/step** end-to-end).
3. **`r4d.so`** (`libr4d` `b9e42ab` + `r4d_radiance_extras_rx9.patch`):
   - One-shot P2P-BAR all-reduce (`ar_oneshot_2rank_exact` + 6-bit WHT `ar_oneshot_2rank_wht6`), replacing `PYNCCL` on all 80 all-reduces/step.
   - Fused `gfx1201` GatedDeltaNet (`gdn_chunk_scan`, `gdn_conv_prep/update`, `gdn_kkt_solve`, `gdn_recurrent_update`, `gdn_fused_update`, `gdn_gated_rmsnorm`) for all 30 `linear_attention` layers (`head_k=128, head_v=128, conv_w=4`).
4. **`radiance_mxfp4_fp8.so`** + **`radiance_verifyhead` / `radiance_drafthead`**:
   - W4A8 FP8-WMMA GEMM + decode kernel (`WPERM=1`) for dense MXFP4 linears, plus int2 `lm_head` + top-80 exact rerank for DFlash2.
5. **`gfx1201` vLLM C++/HIP extensions**:
   - Auto-extracts `_C.abi3.so`, `_C_stable_libtorch.abi3.so`, `_moe_C_stable_libtorch.abi3.so`, `_rocm_C.abi3.so` from `vllm/vllm-openai-rocm:nightly` once (the `qwen4` image omits `gfx1201`).
6. **Qwen4 DFlash2 + QSA overlay patches** (verified via `verify_overlay.py`):
   - `vllm/models/qwen4_exp/amd/model.py`: `EagleModelMixin` + `SupportsEagle3` auxiliary hidden-state capture (upstream `vllm#66787`), defaulting to `RADIANCE_QWEN4_AUX_TAP=block_input` (for `RadixArk/Qwen4-35B-A3B-Dflash2`; set `hc_mean` for `incoai` drafters).
   - `vllm/model_executor/models/config.py`: admits `dflash` and `dspark` on `Qwen4Exp`.
   - `vllm/models/qwen4_exp/common/qsa_indexer.py`: rounds QSA compressor ring capacity to a power-of-2 multiple of `compress_ratio` (`16` for `K=7`) so `block_size % capacity == 0`.
   - `vllm/model_executor/layers/fused_moe/experts/ocp_mx_emulation_moe.py`: dispatches `M <= 64` to `radiance_mxfp4_moe.so` and sets `RADIANCE_SKIP_ACT_QDQ=1` for prefill fallback.

## Serve

```bash
./serve.sh                              # Qwen4-35B-A3B-Quark-MXFP4 + DFlash2 (K=7), TP=2, port 8080
DRAFTER=mtp ./serve.sh                  # Native Qwen4 MTP-3 instead of DFlash2
DRAFTER= ./serve.sh                     # No speculative decoding
GPUS=0 ./serve.sh                       # Single R9700 (TP=1)
PREPARE_ONLY=1 DETACH=0 ./serve.sh      # Build kernels + apply & verify overlay only
```

## Verified Results (2× Radeon AI PRO R9700, PCIe Gen5 x8, TP=2, 2026-12-04)

Target: `alperen-albayrak/Qwen4-35B-A3B-Quark-MXFP4` + Draft: `RadixArk/Qwen4-35B-A3B-Dflash2` (`K=7`).
Validation: `vnext/tests/functest.py` **`ALL PASS`** (tools, vision, JSON schema, reasoning, thinking-off) and `vnext/tests/cachecorrect.py` **`3/3 PASS`** at 11.8K tokens.

| Setup | Spec Decode | KV Pool | Step Time | T=0 Mean tok/s (AL) | T=1 Mean tok/s (AL) |
|---|---|---:|---:|---:|---:|
| Official vLLM `qwen4` (stock, `PYNCCL`, FLA GDN, emulation MoE) | MTP-3 (`K=3`) | 1.57M | ~37.9 ms | 67.5 *(2.56, warm single prompt)* | — |
| Radiance fork `qwen4/` v1 (`r4d.so` AR + GDN + W4A8 + int2 head) | DFlash2 (`K=7`) | 1.27M | ~31.4 ms | 92.9 *(3.42)* | 88.5 *(3.23)* |
| Radiance fork `qwen4/` v2 (`+ radiance_mxfp4_moe.so`) | DFlash2 (`K=7`) | 1.27M | ~18.5 ms | 160.2 *(3.43)* | 141.6 *(3.13)* |
| **Radiance fork `qwen4/` v3 (`+ radiance_qwen4_hc.so` BF16-WMMA)** | **DFlash2 (`K=7`)** | **1.27M** | **~15.7 ms** | **190.2 *(3.49)*** | **160.9 *(3.08)*** |
| Radiance fork `vnext/` (DaisyRose-27B MXFP4, `vnext/RESULTS.md`) | DFlash2 (`K=7`) | 0.84M | ~24.7 ms | 171.3 *(4.17)* | 157.6 *(~4.0)* |

### 18-Prompt `vnext/tests/specdec_compare.py` Breakdown (Radiance `qwen4/` v3)

| Category | T=0 tok/s | T=0 AL | T=1.0 (`top_p=0.95, top_k=20`) tok/s | T=1.0 AL |
|---|---:|---:|---:|---:|
| **Math** | **334.6** | **5.90** | **282.9** | **5.06** |
| **Code** | **243.1** | **3.96** | **213.1** | **3.65** |
| **Agent** | **171.4** | **2.80** | **140.2** | **2.40** |
| **Chat** | **155.6** | **2.50** | **127.1** | **2.14** |
| **Turkish** | **144.6** | **2.30** | **127.0** | **2.13** |
| **Overall mean** | **190.2** | **3.49** | **160.9** | **3.08** |
