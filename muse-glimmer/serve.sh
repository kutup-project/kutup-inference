#!/usr/bin/env bash
# Serve Muse-Glimmer-1.5-30B MXFP4 (+ optional DFlash-2 assistant) with Radiance gfx1201 kernels
# (radiance_mxfp4_fp8.so + r4d.so) on one or two AMD Radeon AI PRO R9700 (gfx1201).
#
#   ./serve.sh                                  Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4 + DFlash-2 MXFP4 (K=7), TP=2, port 8080
#   DRAFTER=Muse-Glimmer-1.5-30B-assistant-FP8 ./serve.sh       FP8 drafter variant
#   MODEL=Muse-Glimmer-1.5-30B-Quark-MXFP4-FP8Attn ./serve.sh   FP8 attention variant
#   DRAFTER= ./serve.sh                         No speculative decoding
#   GPUS=0 ./serve.sh                           Single R9700 (TP=1, 128K ctx, DFlash-2 MXFP4 K=7 + host embed_tokens)
#   GPUS=0 DRAFTER= ./serve.sh                  Single R9700 (TP=1, 128K ctx, no drafter, 265K KV)
#   MODELS=/path ./serve.sh                     Checkpoint directory (default ~/models)
#   DRY_RUN=1 ./serve.sh                        Print docker command without running
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE"); QWEN4="$REPO/qwen4"
die() { echo "muse-glimmer/serve.sh: $*" >&2; exit 1; }

IMAGE=${IMAGE:-$(awk '{print $NF; exit}' "$QWEN4/BASE")}
MODELS=${MODELS:-$HOME/models}
MODEL=${MODEL:-Muse-Glimmer-1.5-30B-Quark-AWQ-MXFP4}
SERVED_NAMES=${SERVED_NAMES:-Muse-Glimmer-1.5-30B}
NAME=${NAME:-radiance-muse-glimmer}; PORT=${PORT:-8080}; HOST=${HOST:-0.0.0.0}; GPUS=${GPUS:-0,1}
TP=$(awk -F, '{print NF}' <<<"$GPUS")
if [ "$TP" = 1 ]; then
  DRAFTER=${DRAFTER-Muse-Glimmer-1.5-30B-assistant-MXFP4}
  EMBED_HOST=${RADIANCE_EMBED_HOST:-1}
  KV_DTYPE=${KV_DTYPE:-auto}
  MAXLEN=${MAXLEN:-131072}; MAXSEQS=${MAXSEQS:-4}; CHUNK=${CHUNK:-4096}
else
  DRAFTER=${DRAFTER-Muse-Glimmer-1.5-30B-assistant-MXFP4}
  EMBED_HOST=${RADIANCE_EMBED_HOST:-1}
  KV_DTYPE=${KV_DTYPE:-fp8}
  MAXLEN=${MAXLEN:-auto}; MAXSEQS=${MAXSEQS:-8}; CHUNK=${CHUNK:-8192}
fi
GPU_UTIL=${GPU_UTIL:-0.90}
VIDEO=${VIDEO:-0}
KV_MEM=${KV_MEM:-}; KV_OFFLOAD_GB=${KV_OFFLOAD_GB:-0}
TOOLS=${TOOLS:-1}; TOOL_PARSER=${TOOL_PARSER:-muse_glimmer}; REASONING_PARSER=${REASONING_PARSER:-muse_glimmer}
STATE=${STATE:-$HOME/.cache/radiance-qwen4}
R4D_SRC=${R4D_SRC:-$HOME/.cache/radiance-libr4d/b9e42ab-rx9}

[ -d "$MODELS/$MODEL" ] || die "model not found: $MODELS/$MODEL"
if [ -z "${SPEC+x}" ]; then
  if [ -n "$DRAFTER" ]; then
    [ -d "$MODELS/$DRAFTER" ] || die "drafter not found: $MODELS/$DRAFTER (set DRAFTER= for none)"
    SPEC_K=${SPEC_K:-7}
    SPEC='{"method":"dflash","model":"/models/'"$DRAFTER"'","num_speculative_tokens":'"$SPEC_K"',"kv_cache_dtype":"bfloat16","attention_backend":"TRITON_ATTN","draft_sample_method":"greedy"}'
  else
    SPEC=
  fi
fi

# Fetch & patch libr4d if missing
R4D_PIN=b9e42ab
if [ ! -d "$R4D_SRC" ]; then
  echo "[radiance-muse-glimmer] fetching libr4d $R4D_PIN (+rx9 patch) into $R4D_SRC" >&2
  tmp="$R4D_SRC.partial"; rm -rf "$tmp"; mkdir -p "$(dirname "$R4D_SRC")"
  git clone -q https://codeberg.org/StillDeadcode/libr4d.git "$tmp"
  git -C "$tmp" checkout -q "$R4D_PIN"
  git -C "$tmp" apply "$REPO/r4d_radiance_extras_rx9.patch"
  mv "$tmp" "$R4D_SRC"
fi

KEY=$(printf '%s-smq-sw' "$IMAGE" | sha256sum | cut -c1-12)
BUILD=$STATE/$KEY/build; CACHE=$STATE/$KEY/cache
HIP_IDS=$(seq -s, 0 $((TP - 1)))

ENTRY='
set -euo pipefail
SP=$(python3 -c "import sysconfig;print(sysconfig.get_paths()[\"purelib\"])")
export ROCM_PATH="${ROCM_PATH:-${SDK_DEV:-/opt/rocm}}"
if [ ! -f /build/radiance_mxfp4_fp8.so ]; then
  ( cd /build && hipcc -O3 -w -std=c++17 -fPIC -shared --offload-arch=gfx1201 $(python3 -m pybind11 --includes) \
      /patches/radiance_mxfp4_fp8.hip -o /build/radiance_mxfp4_fp8.so.tmp && mv radiance_mxfp4_fp8.so.tmp radiance_mxfp4_fp8.so )
fi
if [ ! -f /build/radiance_fp8_gemm.so ] && [ -f /patches/radiance_fp8_gemm.hip ]; then
  ( cd /build && hipcc -O3 -w -std=c++17 -fPIC -shared --offload-arch=gfx1201 $(python3 -m pybind11 --includes) \
      /patches/radiance_fp8_gemm.hip -o /build/radiance_fp8_gemm.so.tmp && mv radiance_fp8_gemm.so.tmp radiance_fp8_gemm.so )
fi
if [ ! -f /build/r4d.so ]; then
  rm -rf /build/r4d-src && cp -r /r4d-src /build/r4d-src
  ( cd /build/r4d-src && rm -f ./*.o r4d.so && GFX_ARCH=gfx1201 OUT=/build/r4d.so.tmp ./build.sh && mv /build/r4d.so.tmp /build/r4d.so )
fi
cp /build/radiance_mxfp4_fp8.so /build/r4d.so "$SP"/
[ -f /build/radiance_fp8_gemm.so ] && cp /build/radiance_fp8_gemm.so "$SP"/
python3 /overlay/apply_overlay.py | grep -v "^  \(BASE\|NEW\) " || true
ARGS=()
[ -n "${MAXLEN:-}" ] && [ "${MAXLEN}" != "auto" ] && ARGS+=(--max-model-len "$MAXLEN")
[ -n "${KV_MEM:-}" ] && ARGS+=(--kv-cache-memory-bytes "$KV_MEM")
[ "${KV_OFFLOAD_GB:-0}" != "0" ] && ARGS+=(--kv-offloading-size "$KV_OFFLOAD_GB" --kv-offloading-backend native)
[ "${VIDEO:-1}" = "0" ] && ARGS+=(--limit-mm-per-prompt '\''{"video":0}'\'')
[ -n "${SPEC:-}" ] && ARGS+=(--speculative-config "$SPEC")
[ -n "${REASONING_PARSER:-}" ] && ARGS+=(--reasoning-parser "$REASONING_PARSER")
[ "${TOOLS:-1}" = 1 ] && ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
# shellcheck disable=SC2086
exec vllm serve "/models/$MODEL" --served-model-name $SERVED_NAMES \
  --host "$HOST" --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-num-seqs "$MAXSEQS" \
  --max-num-batched-tokens "$CHUNK" \
  --kv-cache-dtype "$KV_DTYPE" \
  --enable-prefix-caching "${ARGS[@]}" ${EXTRA:-}
'

CMD=(docker run --name "$NAME" --privileged --ipc host --network host --shm-size 16g
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined
  --device /dev/kfd --device /dev/dri
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)"
  --env-file "$HERE/radiance.env" ${ENVX:+--env-file "$ENVX"}
  -e ROCR_VISIBLE_DEVICES="$GPUS" -e HIP_VISIBLE_DEVICES="$HIP_IDS"
  -e RADIANCE_USE_R4D_AR="${R4D_AR:-1}"
  -e RADIANCE_EMBED_HOST="$EMBED_HOST"
  -e VLLM_CACHE_ROOT=/cache/vllm -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor
  -e TRITON_CACHE_DIR=/cache/triton -e AITER_ROOT_DIR=/cache/aiter
  -e MODEL="$MODEL" -e SERVED_NAMES="$SERVED_NAMES" -e HOST="$HOST" -e PORT="$PORT"
  -e TP="$TP" -e MAXLEN="$MAXLEN" -e MAXSEQS="$MAXSEQS" -e CHUNK="$CHUNK"
  -e GPU_UTIL="$GPU_UTIL" -e KV_DTYPE="$KV_DTYPE" -e KV_MEM="$KV_MEM" -e KV_OFFLOAD_GB="$KV_OFFLOAD_GB" -e VIDEO="$VIDEO"
  -e SPEC="$SPEC" -e TOOLS="$TOOLS" -e TOOL_PARSER="$TOOL_PARSER" -e REASONING_PARSER="$REASONING_PARSER"
  -e EXTRA="${EXTRA:-}"
  -v "$MODELS:/models:ro" -v "$REPO:/patches:ro" -v "$QWEN4:/overlay:ro"
  -v "$R4D_SRC:/r4d-src:ro"
  -v "$BUILD:/build" -v "$CACHE:/cache"
  --entrypoint bash "$IMAGE" -c "$ENTRY")
[ "${DETACH:-1}" = 1 ] && CMD=("${CMD[@]:0:2}" -d "${CMD[@]:2}")

if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
  die "port $PORT is in use (stop the other server first, or pick another PORT)"
fi
mkdir -p "$BUILD" "$CACHE"
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "[radiance-muse-glimmer] $IMAGE | $NAME | port $PORT | TP=$TP | $MODEL | spec=${DRAFTER:-none}" >&2
"${CMD[@]}"
if [ "${DETACH:-1}" = 1 ]; then
  echo "[radiance-muse-glimmer] log: docker logs -f $NAME    stop: docker stop $NAME" >&2
fi
