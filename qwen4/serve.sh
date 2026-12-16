#!/usr/bin/env bash
# Serve Qwen4-35B-A3B MXFP4 with the Radiance gfx1201 kernel suite (r4d.so + radiance_mxfp4_fp8.so
# + Radiance overlay + Qwen4 DFlash2 support) on one or two Radeon AI PRO R9700 (gfx1201).
#
#   ./serve.sh                              Qwen4-35B-A3B-Quark-MXFP4-FP8Attn-FP8PLE + Dflash2-FP8 (K=7), TP=2, port 8080
#   KV_MEM=15500000000 CHUNK=4096 ./serve.sh  Max KV pool on 2x32 GB R9700 (~2.34M tokens / 8.94x @ 262K)
#   MAMBA_SSM_DTYPE=float32 ./serve.sh      Use FP32 GDN SSM state instead of default FP16 (2240-tok blocks)
#   DRAFTER=mtp ./serve.sh                  Use native Qwen4 MTP-3 instead of DFlash2
#   DRAFTER= ./serve.sh                     No speculative decoding
#   GPUS=0 ./serve.sh                       Single-card (TP=1)
#   PREPARE_ONLY=1 DETACH=0 ./serve.sh      Build kernels + apply & verify overlay, no GPU
#   DRY_RUN=1 ./serve.sh                    Print docker command without running
#   MODELS=/path ./serve.sh                 Checkpoint directory (default ~/models, as setup-mxfp4.sh)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
die() { echo "qwen4/serve.sh: $*" >&2; exit 1; }

IMAGE=${IMAGE:-$(awk '{print $NF; exit}' "$HERE/BASE")}
NIGHTLY_SO_IMAGE=${NIGHTLY_SO_IMAGE:-vllm/vllm-openai-rocm:nightly}
MODELS=${MODELS:-$HOME/models}
MODEL=${MODEL:-Qwen4-35B-A3B-Quark-MXFP4-FP8Attn-FP8PLE}
DRAFTER=${DRAFTER-Qwen4-35B-A3B-Dflash2-FP8}
SERVED_NAMES=${SERVED_NAMES:-Qwen4-35B-A3B}
NAME=${NAME:-radiance-qwen4}; PORT=${PORT:-8080}; HOST=${HOST:-0.0.0.0}; GPUS=${GPUS:-0,1}
TP=$(awk -F, '{print NF}' <<<"$GPUS")
MAXLEN=${MAXLEN:-}; MAXSEQS=${MAXSEQS:-8}; CHUNK=${CHUNK:-8192}; GPU_UTIL=${GPU_UTIL:-0.90}
MAMBA_SSM_DTYPE=${MAMBA_SSM_DTYPE-float16}; KV_MEM=${KV_MEM:-}; KV_OFFLOAD_GB=${KV_OFFLOAD_GB:-64}
STATE=${STATE:-$HOME/.cache/radiance-qwen4}
R4D_SRC=${R4D_SRC:-$HOME/.cache/radiance-libr4d/b9e42ab-rx9}
GFX1201_SO=${GFX1201_SO:-$STATE/gfx1201-so}
GFX1201_SO_FROM=${GFX1201_SO_FROM:-}   # optional: a directory that already holds the gfx1201 _C*.so files

[ -d "$MODELS/$MODEL" ] || die "target not found: $MODELS/$MODEL"
if [ -z "${SPEC+x}" ]; then
  if [ "$DRAFTER" = "mtp" ]; then
    SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
  elif [ -n "$DRAFTER" ]; then
    [ -d "$MODELS/$DRAFTER" ] || die "drafter not found: $MODELS/$DRAFTER (DRAFTER=mtp or DRAFTER= for none)"
    SPEC='{"method":"dflash","model":"/models/'"$DRAFTER"'","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","attention_backend":"TRITON_ATTN","draft_sample_method":"greedy"}'
  else
    SPEC=
  fi
fi

# Fetch & patch libr4d (same pinned commit + rx9 patch as vnext) if missing
R4D_PIN=b9e42ab
if [ ! -d "$R4D_SRC" ]; then
  echo "[radiance-qwen4] fetching libr4d $R4D_PIN (+rx9 patch) into $R4D_SRC" >&2
  tmp="$R4D_SRC.partial"; rm -rf "$tmp"; mkdir -p "$(dirname "$R4D_SRC")"
  git clone -q https://codeberg.org/StillDeadcode/libr4d.git "$tmp"
  git -C "$tmp" checkout -q "$R4D_PIN"
  git -C "$tmp" apply "$REPO/r4d_radiance_extras_rx9.patch"
  mv "$tmp" "$R4D_SRC"
fi

# Extract gfx1201-enabled vLLM _C*.so only if the base image omits gfx1201 (e.g. legacy :qwen4 dev tag)
mkdir -p "$GFX1201_SO"
if [[ "$IMAGE" == *:qwen4 ]] && [ ! -f "$GFX1201_SO/_C.abi3.so" ]; then
  if [ -n "$GFX1201_SO_FROM" ] && [ -f "$GFX1201_SO_FROM/_C.abi3.so" ]; then
    cp "$GFX1201_SO_FROM"/*.so "$GFX1201_SO/"
  else
    echo "[radiance-qwen4] extracting gfx1201 _C*.so from $NIGHTLY_SO_IMAGE into $GFX1201_SO" >&2
    docker run --rm --entrypoint bash -v "$GFX1201_SO:/out" "$NIGHTLY_SO_IMAGE" -c \
      'cp /usr/local/lib/python3.14/dist-packages/vllm/{_C.abi3.so,_C_stable_libtorch.abi3.so,_moe_C_stable_libtorch.abi3.so,_rocm_C.abi3.so} /out/'
  fi
fi

KEY=$(printf '%s' "$IMAGE" | sha256sum | cut -c1-12)
BUILD=$STATE/$KEY/build; CACHE=$STATE/$KEY/cache
HIP_IDS=$(seq -s, 0 $((TP - 1)))

EXTRA_ARGS="${EXTRA:-}"
if [ "${KV_OFFLOAD_GB:-0}" != "0" ] && [ -n "${KV_OFFLOAD_GB:-}" ]; then
  EXTRA_ARGS="$EXTRA_ARGS --kv-offloading-backend native --kv-offloading-size $KV_OFFLOAD_GB"
fi

CMD=(docker run --name "$NAME" --privileged --ipc host --network host --shm-size 16g
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined
  --device /dev/kfd --device /dev/dri
  --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)"
  --env-file "$HERE/radiance.env" ${ENVX:+--env-file "$ENVX"}
  -e ROCR_VISIBLE_DEVICES="$GPUS" -e HIP_VISIBLE_DEVICES="$HIP_IDS"
  -e RADIANCE_USE_R4D_AR="${R4D_AR:-1}"
  -e VLLM_CACHE_ROOT=/cache/vllm -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor
  -e TRITON_CACHE_DIR=/cache/triton -e AITER_ROOT_DIR=/cache/aiter
  -e PREPARE_ONLY="${PREPARE_ONLY:-0}" -e MODEL="$MODEL" -e SERVED_NAMES="$SERVED_NAMES"
  -e HOST="$HOST" -e PORT="$PORT" -e TP="$TP" -e MAXLEN="$MAXLEN" -e MAXSEQS="$MAXSEQS"
  -e CHUNK="$CHUNK" -e GPU_UTIL="$GPU_UTIL" -e MAMBA_SSM_DTYPE="$MAMBA_SSM_DTYPE" -e KV_MEM="$KV_MEM"
  -e SPEC="$SPEC" -e TOOLS="${TOOLS:-1}"
  -e EXTRA="$EXTRA_ARGS"
  -v "$MODELS:/models:ro" -v "$REPO:/patches:ro" -v "$HERE:/overlay:ro"
  -v "$R4D_SRC:/r4d-src:ro" -v "$GFX1201_SO:/gfx1201-so:ro"
  -v "$BUILD:/build" -v "$CACHE:/cache"
  --entrypoint bash "$IMAGE" /overlay/entrypoint.sh)
[ "${DETACH:-1}" = 1 ] && CMD=("${CMD[@]:0:2}" -d "${CMD[@]:2}")

if [ -n "${DRY_RUN:-}" ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
if [ "${PREPARE_ONLY:-0}" != 1 ] && ss -ltn 2>/dev/null | grep -q ":$PORT "; then
  die "port $PORT is in use (stop the other server first, or pick another PORT)"
fi
mkdir -p "$BUILD" "$CACHE"
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "[radiance-qwen4] $IMAGE | $NAME | port $PORT | TP=$TP | $MODEL | spec=${DRAFTER:-none}" >&2
"${CMD[@]}"
if [ "${DETACH:-1}" = 1 ]; then
  echo "[radiance-qwen4] log: docker logs -f $NAME    stop: docker stop $NAME" >&2
fi
