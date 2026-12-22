#!/usr/bin/env bash
# build_deepseek41_pack.sh — Build an official-source DeepSeek-V4.1-Flash-1214 .basalt pack
# directly from unsloth/DeepSeek-V4.1-Flash-1214-GGUF + official deepseek-ai/DeepSeek-V4.1-Flash-1214
# (mtp.* DSpark drafter shards) with zero third-party repackagers.
#
# Usage:
#   ./build_deepseek41_pack.sh <QUANT> [OUT_DIR]
#   e.g.:
#     ./build_deepseek41_pack.sh UD-IQ1_M /home/aa/_e/inference/models/kutup-ds41-iq1m
#     ./build_deepseek41_pack.sh UD-IQ2_XXS /home/aa/_e/inference/models/kutup-ds41-iq2xxs
#
# Optional env vars:
#   ENGRAM_GGUF=/path/to/engram-IQ4_NL.gguf  Swap in a smaller Engram shard (e.g., IQ4_NL 111 GB
#                                            for UD-IQ2_XXS so total stays ~276 GB in VRAM+DDR5)
#   SKIP_MMPROJ=1                            Omit vision projector
#   SKIP_DSPARK=1                            Omit DSpark drafter
#   UPLOAD_REPO=kutup-project/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-Strata  Upload to HF after build
set -euo pipefail

QUANT="${1:?Usage: $0 <UD-IQ1_M|UD-IQ2_XXS|UD-Q2_K_XL> [OUT_DIR]}"
OUT_DIR="${2:-/home/aa/_e/inference/models/kutup-ds41-${QUANT}}"
CONV_DIR="/home/aa/_e/development/kutup-project/kutup-strata/tools/ds41_convert"
WORK_DIR="${OUT_DIR}/src"
GGUF_DIR="${WORK_DIR}/gguf"
DSPARK_DIR="${WORK_DIR}/dspark"
OUT_PACK="${OUT_DIR}/DeepSeek-V4.1-Flash-1214-${QUANT}-Kutup.basalt"

mkdir -p "${GGUF_DIR}" "${DSPARK_DIR}"

echo "[1/4] Downloading official Unsloth ${QUANT} GGUF shards..."
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF \
  --include "${QUANT}/*" \
  --local-dir "${GGUF_DIR}"

FIRST_SHARD="$(ls "${GGUF_DIR}/${QUANT}"/*-00001-of-*.gguf | head -n 1)"
[ -n "${FIRST_SHARD}" ] || { echo "Error: first GGUF shard not found in ${GGUF_DIR}/${QUANT}"; exit 1; }

EXTRA_ARGS=()
if [ "${SKIP_MMPROJ:-0}" != "1" ]; then
  echo "[2/4] Downloading official Unsloth mmproj-BF16.gguf..."
  hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF \
    --include "mmproj-BF16.gguf" \
    --local-dir "${GGUF_DIR}"
  EXTRA_ARGS+=(--mmproj "${GGUF_DIR}/mmproj-BF16.gguf")
fi

if [ "${SKIP_DSPARK:-0}" != "1" ]; then
  echo "[3/4] Downloading official deepseek-ai DSpark (mtp.*) shards..."
  hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --include "config.json" \
    --include "model.safetensors.index.json" \
    --include "tokenizer.json" \
    --include "tokenizer_config.json" \
    --include "model-00044-of-00048.safetensors" \
    --include "model-00045-of-00048.safetensors" \
    --include "model-00046-of-00048.safetensors" \
    --local-dir "${DSPARK_DIR}"
  EXTRA_ARGS+=(--dspark "${DSPARK_DIR}")
fi

echo "[4/4] Converting official shards -> ${OUT_PACK}..."
PYTHONPATH="${CONV_DIR}" uv run --with numpy --with safetensors --with regex python3 "${CONV_DIR}/convert.py" \
  --gguf "${FIRST_SHARD}" \
  "${EXTRA_ARGS[@]}" \
  --out "${OUT_PACK}" \
  --force

echo "[verify] Checking pack with strata-ds41 --info..."
/home/aa/_e/development/kutup-project/kutup-strata/build-hip/src/deepseek41/strata-ds41 \
  --model "${OUT_PACK}" --info

if [ -n "${UPLOAD_REPO:-}" ]; then
  echo "[upload] Uploading ${OUT_PACK} to ${UPLOAD_REPO}..."
  hf repos create "${UPLOAD_REPO}" --type model --exist-ok || true
  hf upload "${UPLOAD_REPO}" "${OUT_PACK}" "$(basename "${OUT_PACK}")"
fi

echo "Done! Pack ready at: ${OUT_PACK}"
