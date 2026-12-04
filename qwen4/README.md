# qwen4: Radiance gfx1201 overlay for Qwen4-35B-A3B MXFP4 + DFlash2

Full Radiance `gfx1201` (dual Radeon AI PRO R9700, TP=2) overlay on top of
`vllm/vllm-openai-rocm:qwen4` (`v0.35.0.dev0`, commit `683f0b06219e`), following the same
architecture as `../vnext/` while keeping `../vnext/` untouched on `v0.34.0` for DaisyRose-27B.

## What this overlay provides on `gfx1201`

1. **Native Radiance `gfx1201` HIP modules** (compiled automatically per image into `~/.cache/radiance-qwen4/<key>/build`):
   - `r4d.so` (`libr4d` `b9e42ab` + `r4d_radiance_extras_rx9.patch`):
     - One-shot P2P-BAR all-reduce (`ar_oneshot_2rank_exact` + 6-bit WHT `ar_oneshot_2rank_wht6`), replacing `PYNCCL` on all 80 all-reduces/step.
     - Fused `gfx1201` GatedDeltaNet (`gdn_chunk_scan`, `gdn_conv_prep/update`, `gdn_kkt_solve`, `gdn_recurrent_update`, `gdn_fused_update`, `gdn_gated_rmsnorm`) for all 30 `linear_attention` layers (`head_k=128, head_v=128, conv_w=4`).
   - `radiance_mxfp4_fp8.so`: W4A8 FP8-WMMA GEMM + decode kernel (`M<=64`, `WPERM=1`) for dense MXFP4 linears.
   - `radiance_verifyhead` / `radiance_drafthead`: int2 `lm_head` + top-80 exact rerank for DFlash2.
2. **`gfx1201` vLLM C++/HIP extensions**: automatically extracts `_C.abi3.so`, `_C_stable_libtorch.abi3.so`, `_moe_C_stable_libtorch.abi3.so`, `_rocm_C.abi3.so` from `vllm/vllm-openai-rocm:nightly` once (since the `qwen4` image omits `gfx1201`).
3. **Qwen4 DFlash2 + `gfx1201` fixes** (in `manifest.tsv`, verified by `verify_overlay.py`):
   - `vllm/models/qwen4_exp/amd/model.py`: `EagleModelMixin` + `SupportsEagle3` auxiliary hidden-state capture (upstream `vllm#66787`). Defaults to `RADIANCE_QWEN4_AUX_TAP=block_input` (required by `RadixArk/Qwen4-35B-A3B-Dflash2`; set `hc_mean` for `incoai` drafters).
   - `vllm/model_executor/models/config.py`: admits `dflash` and `dspark` speculative methods on `Qwen4Exp`.
   - `vllm/models/qwen4_exp/common/qsa_indexer.py`: rounds QSA compressor ring capacity to a power-of-2 multiple of `compress_ratio` (`16` for `K=7`) so `block_size % capacity == 0`.
   - `vllm/model_executor/layers/fused_moe/experts/ocp_mx_emulation_moe.py`: `RADIANCE_SKIP_ACT_QDQ=1` skips fake `BF16->MXFP4->BF16` activation QDQ on MoE experts.

## Serve

```bash
./serve.sh                              # Qwen4-35B-A3B-Quark-MXFP4 + DFlash2 (K=7), TP=2, port 8080
DRAFTER=mtp ./serve.sh                  # Native Qwen4 MTP-3 instead of DFlash2
DRAFTER= ./serve.sh                     # No speculative decoding
GPUS=0 ./serve.sh                       # Single R9700 (TP=1)
PREPARE_ONLY=1 DETACH=0 ./serve.sh      # Build kernels + apply & verify overlay only
```

## Verified results (2× Radeon AI PRO R9700, PCIe Gen5 x8, TP=2, 2026-12-04)

Models: `alperen-albayrak/Qwen4-35B-A3B-Quark-MXFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (`K=7`).
Validation: `vnext/tests/functest.py` (`ALL PASS`: tools, vision, JSON schema, reasoning, thinking-off) and `vnext/tests/cachecorrect.py` (`3/3 PASS` at 11.8K tokens).

| Setup | Spec decode | KV pool | Step time | T=0 tok/s (AL) | T=1 tok/s (AL) | Notes |
|---|---|---:|---:|---:|---:|---|
| Official vLLM `qwen4` (stock, `PYNCCL`, FLA GDN) | MTP-3 (`K=3`) | 1.57M | ~37.9 ms | 67.5 (2.56) | — | Warm single coding prompt; needs `gfx1201` `_C*.so` |
| **Radiance fork `qwen4/`** (`r4d.so` AR + GDN + W4A8 + int2 head) | **DFlash2 (`K=7`)** | **1.27M** | **~31 ms** | **92.9 mean** (3.42) — **172.5 math** (5.75), **115.4 code** (3.84), **87.0 agent** (2.79), **76.1 chat** (2.41), **69.0 Turkish** (2.30) | **88.5 mean** (3.23) — **160.1 math** (5.43), **107.6 code** (3.61) | 18-prompt `vnext/tests/specdec_compare.py` |
| **Radiance fork `vnext/`** (DaisyRose-27B MXFP4) | DFlash2 (`K=7`) | 0.84M | ~24.7 ms | **171.3 mean** (4.17) | **157.6 mean** (~4.0) | 18-prompt `specdec_compare.py` (`vnext/RESULTS.md`) |

Why Qwen4 (`~31 ms/step`) is ~6 ms/step slower than DaisyRose-27B (`~24.7 ms/step`) on `gfx1201`:
Qwen4's 256-expert MXFP4 MoE layers currently run `OCP_MXQuantizationEmulationTritonExperts` (routed-expert MXFP4→BF16 dequant + generic Triton BF16 MoE, because vLLM's native Triton MXFP4 MoE rejects `SiLU`), whereas DaisyRose-27B is a dense model running 100% on `radiance_mxfp4_fp8.so` W4A8 FP8-WMMA.
