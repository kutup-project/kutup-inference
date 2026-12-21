#!/usr/bin/env bash
# Single-command Kutup quantization + optional HF publish pipeline.
#
# Examples:
#   ./quant/run_pipeline.sh --family muse-glimmer --scheme awq-mxfp4 \
#     --src /mnt/tns-ai-models/bf16/Muse-Glimmer-1.5-30B-abliterated \
#     --dst /home/aa/_e/inference/models/Muse-Glimmer-1.5-30B-abliterated-Quark-AWQ-MXFP4 \
#     --publish kutup-project/Muse-Glimmer-1.5-30B-abliterated-Quark-AWQ-MXFP4
#
#   ./quant/run_pipeline.sh --family qwen4 --scheme mxfp4-fp8attn-bf16ple \
#     --src /mnt/tns-ai-models/bf16/Qwen4-35B-A3B \
#     --dst /home/aa/_e/inference/models/Qwen4-35B-A3B-Quark-MXFP4-FP8Attn-BF16PLE
#
#   ./quant/run_pipeline.sh --family dflash2 --scheme mxfp4 \
#     --src /mnt/tns-ai-models/bf16/Muse-Glimmer-1.5-30B-assistant \
#     --dst /home/aa/_e/inference/models/Muse-Glimmer-1.5-30B-assistant-MXFP4
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
IMAGE=${QUARK_IMAGE:-$(awk '{print $NF; exit}' "$REPO/qwen4/BASE")}
QUARK_SRC=${QUARK_SRC:-$HOME/_e/development/quant-work/quark013/Quark}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
GPU=${GPU:-0}

FAMILY=""
SCHEME=""
SRC=""
DST=""
PUBLISH=""
CALIB_SAMPLES=128
DRY_RUN=${DRY_RUN:-0}

die() { echo "run_pipeline.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --family) FAMILY="$2"; shift 2 ;;
    --scheme) SCHEME="$2"; shift 2 ;;
    --src) SRC="$2"; shift 2 ;;
    --dst) DST="$2"; shift 2 ;;
    --publish) PUBLISH="$2"; shift 2 ;;
    --calib-samples) CALIB_SAMPLES="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) die "unknown arg: $1" ;;
  esac
done

[ -n "$FAMILY" ] || die "--family is required (muse-glimmer | qwen4 | dflash2)"
[ -n "$SRC" ] || die "--src is required"
[ -n "$DST" ] || die "--dst is required"
[ -d "$SRC" ] || die "source directory not found: $SRC"

mkdir -p "$DST"
SRC_ABS=$(readlink -f "$SRC")
DST_ABS=$(readlink -f "$DST")
UID_NUM=$(id -u)
GID_NUM=$(id -g)

case "$FAMILY" in
  muse-glimmer)
    SCHEME=${SCHEME:-awq-mxfp4}
    INNER="pip install -q --no-build-isolation --no-deps -e /quark && python3 /quant/quantize_muse_glimmer.py --src /src --dst /dst --scheme $SCHEME --calib-samples $CALIB_SAMPLES --device cuda:0 && chown -R $UID_NUM:$GID_NUM /dst"
    ;;
  qwen4)
    SCHEME=${SCHEME:-mxfp4-fp8attn-bf16ple}
    INNER="pip install -q --no-build-isolation --no-deps -e /quark && python3 /quant/quantize_qwen4.py --src /src --dst /dst --scheme $SCHEME --device cuda:0 && chown -R $UID_NUM:$GID_NUM /dst"
    ;;
  dflash2)
    SCHEME=${SCHEME:-mxfp4}
    if [ "$SCHEME" = "mxfp4" ]; then
      INNER="python3 /repo/muse-glimmer/quantize_dflash2_mxfp4.py --src /src --dst /dst --device cuda:0 && chown -R $UID_NUM:$GID_NUM /dst"
    elif [ "$SCHEME" = "fp8" ]; then
      INNER="python3 /repo/qwen4/tools/quantize_dflash2_fp8.py --src /src --dst /dst && chown -R $UID_NUM:$GID_NUM /dst"
    else
      die "dflash2 scheme must be mxfp4 or fp8, got: $SCHEME"
    fi
    ;;
  *) die "unsupported --family: $FAMILY (expected muse-glimmer | qwen4 | dflash2)" ;;
esac

DOCKER_CMD=(
  docker run --rm --ipc host --shm-size 16g
  --device /dev/kfd --device /dev/dri
  --group-add "$(getent group video | cut -d: -f3)"
  --group-add "$(getent group render | cut -d: -f3)"
  -e ROCR_VISIBLE_DEVICES="$GPU"
  -e HF_HOME=/hf_cache
  -v "$SRC_ABS:/src:ro"
  -v "$DST_ABS:/dst"
  -v "$HERE:/quant:ro"
  -v "$REPO:/repo:ro"
  -v "$HF_CACHE:/hf_cache"
)
if [ "$FAMILY" != "dflash2" ]; then
  [ -d "$QUARK_SRC" ] || die "Quark checkout not found at $QUARK_SRC (set QUARK_SRC=/path/to/Quark)"
  DOCKER_CMD+=(-v "$QUARK_SRC:/quark:ro")
fi
DOCKER_CMD+=(--entrypoint bash "$IMAGE" -lc "$INNER")

if [ "$DRY_RUN" = "1" ]; then
  printf '%q ' "${DOCKER_CMD[@]}"; echo
  [ -n "$PUBLISH" ] && echo "hf repos create $PUBLISH --type model --exist-ok && hf upload $PUBLISH $DST_ABS"
  exit 0
fi

echo "[kutup-quant] Running $FAMILY ($SCHEME): $SRC_ABS -> $DST_ABS (GPU $GPU)"
"${DOCKER_CMD[@]}"

if [ -n "$PUBLISH" ]; then
  echo "[kutup-quant] Publishing $DST_ABS -> https://huggingface.co/$PUBLISH"
  hf repos create "$PUBLISH" --type model --exist-ok
  hf upload "$PUBLISH" "$DST_ABS" --commit-message "Upload $FAMILY ($SCHEME) quantized with kutup-inference/quant"
fi
