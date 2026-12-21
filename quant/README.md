# kutup-inference/quant — Reproducible Quantization & Verification Pipeline

Versioned AMD Quark + OCP-MXFP4 quantization scripts and automated vLLM/Radiance verification gate for `kutup-project` Hugging Face checkpoints on AMD Radeon AI PRO R9700 (`gfx1201`).

## Scripts
- `quantize_muse_glimmer.py` — Layer-streamed AWQ + OCP-MXFP4 (`awq-mxfp4`, recommended) or fast file-to-file `mxfp4-fp8attn` for Meta `Muse-Glimmer-1.5-30B` and abliterated derivatives. Auto-copies `chat_template.jinja`, processor/tokenizer files, license, and writes `kutup_quant_manifest.json`.
- `quantize_qwen4.py` — File-to-file Quark MXFP4 + FP8Attn (`mxfp4-fp8attn-bf16ple`, `mxfp4-fp8attn-fp8ple`, `mxfp4`) for `Qwen4-35B-A3B` and derivatives.
- `run_pipeline.sh` — Single-command containerized runner (quantizes inside `vllm/vllm-openai-rocm:v0.35.0`, fixes host ownership, and optionally publishes to Hugging Face).
- `verify_bench.py` — Post-quantization quality & speed gate (checks `/v1/models`, `0` AITER fallbacks, tool calling, 1-stream decode, 8× concurrent decode, cold prefill, spec acceptance, and greedy output hash).

## Quick Examples

```bash
# 1) Quantize Muse-Glimmer-1.5-30B (e.g. when orcarouter BF16 drops) & publish
./quant/run_pipeline.sh \
  --family muse-glimmer --scheme awq-mxfp4 \
  --src /mnt/tns-ai-models/bf16/Muse-Glimmer-1.5-30B-abliterated \
  --dst ~/models/Muse-Glimmer-1.5-30B-abliterated-Quark-AWQ-MXFP4 \
  --publish kutup-project/Muse-Glimmer-1.5-30B-abliterated-Quark-AWQ-MXFP4

# 2) Quantize a DFlash-2 drafter to OCP-MXFP4 (1.7 GB)
./quant/run_pipeline.sh \
  --family dflash2 --scheme mxfp4 \
  --src /mnt/tns-ai-models/bf16/Muse-Glimmer-1.5-30B-assistant \
  --dst ~/models/Muse-Glimmer-1.5-30B-assistant-MXFP4

# 3) Verify & benchmark a live server
python3 ./quant/verify_bench.py --container radiance-muse-glimmer --json-out /tmp/bench.json
```
