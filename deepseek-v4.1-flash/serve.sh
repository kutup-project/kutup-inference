#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BINARY="${DS41_BINARY:-/home/aa/_e/development/kutup-project/kutup-strata/build-hip/src/deepseek41/strata-ds41}"
MODEL="${DS41_MODEL:-/home/aa/_e/inference/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-Basalt/DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt}"
PROFILE="${DS41_PROFILE:-/home/aa/_e/development/kutup-project/kutup-strata/data/profiles/deepseek41-40x384.prof}"
USER_PROFILE="${DS41_USER_PROFILE:-${HOME}/.cache/kutup-strata/ds41-user.prof}"
TOK_DIR="${DS41_TOK_DIR:-/home/aa/_e/inference/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-Basalt/tokenizer}"
GPUS="${DS41_GPUS:-0,1}"
MAX_CTX="${DS41_MAX_CTX:-1048576}"
KV_FMT="${DS41_KV:-fp8}"
VRAM_RESERVE="${DS41_VRAM_RESERVE_MIB:-2048}"
DSPARK="${DS41_DSPARK:-1}"
DSPARK_PROFILE="${DS41_DSPARK_PROFILE:-/home/aa/_e/development/kutup-project/kutup-strata/data/profiles/deepseek41-dspark-3x128.prof}"
DSPARK_EXPERTS="${DS41_DSPARK_EXPERTS:-64}"
DSPARK_DRAFTS="${DS41_DSPARK_DRAFTS:-5}"
PORT="${DS41_PORT:-8080}"
SERVED_NAME="${DS41_SERVED_NAME:-DeepSeek-V4.1-Flash-1214-UD-IQ1_M}"

EXTRA_ARGS=()
if [[ "${DSPARK}" == "1" ]]; then
  EXTRA_ARGS+=(--dspark --dspark-profile "${DSPARK_PROFILE}" --dspark-experts "${DSPARK_EXPERTS}" --dspark-drafts "${DSPARK_DRAFTS}")
fi

exec uv run --with regex --with jinja2 --with fastapi --with uvicorn \
  python3 "${SCRIPT_DIR}/openai_server.py" \
  --binary "${BINARY}" \
  --model "${MODEL}" \
  --tokenizer-dir "${TOK_DIR}" \
  --profile "${PROFILE}" \
  --user-profile "${USER_PROFILE}" \
  --served-model-name "${SERVED_NAME}" \
  --gpus "${GPUS}" \
  --max-context "${MAX_CTX}" \
  --kv "${KV_FMT}" \
  --vram-reserve-mib "${VRAM_RESERVE}" \
  --port "${PORT}" \
  "${EXTRA_ARGS[@]}"
