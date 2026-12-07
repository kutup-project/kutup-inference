#!/usr/bin/env bash
# Single-R9700 (TP=1) launcher for Qwen4-35B-A3B (FP8 PLE copy) + DFlash2 via ./serve.sh.
# Fits on 1x Radeon AI PRO R9700 (32 GB VRAM) + <=34 GB host RAM with 200K context and images enabled.
#
#   ./serve-tp1.sh                                  # defaults: FP8 PLE, 200K ctx, 3.1 GiB KV, images on
#   PREFIX_CACHE=0 ./serve-tp1.sh                   # adds --no-enable-prefix-caching
#   TEXT_ONLY=1 ./serve-tp1.sh                      # drop the vision tower (no image input)
#   DRAFT_KV=fp8 ./serve-tp1.sh                     # draft KV in fp8 (no context gain, ~2x slower)
#   MEM_LIMIT=0 RESTART=no ./serve-tp1.sh           # disable Docker RAM cap / restart policy
#   WAIT=1 ./serve-tp1.sh                           # block until ready / exited, print KV summary
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

NAME=${NAME:-radiance-qwen4}
MODEL=${MODEL:-Qwen4-35B-A3B-Quark-MXFP4-FP8Attn-FP8PLE}
GPUS=${GPUS:-0}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
MAXLEN=${MAXLEN:-204800}
MAXSEQS=${MAXSEQS:-1}
CHUNK=${CHUNK:-2048}
GPU_UTIL=${GPU_UTIL:-0.95}
TEXT_ONLY=${TEXT_ONLY:-0}
PREFIX_CACHE=${PREFIX_CACHE:-1}
DRAFT_KV=${DRAFT_KV:-bfloat16}
VIDEO=${VIDEO:-0}
# KV_MEM_GIB sets the KV cache size explicitly (--kv-cache-memory). Without it, vLLM's extensible
# KV cache keeps a fixed 3 GiB of device memory free on ROCm (KV_CACHE_MARGIN_FLOOR_BYTES) on top of
# the activation reserve, which caps context at ~141K with images enabled. 0 = let vLLM decide.
KV_MEM_GIB=${KV_MEM_GIB:-3.1}
# IMG_MAX_PIXELS caps one image's pixel count (the checkpoint allows 16.7M px = 16,384 tokens, and
# vLLM reserves activation memory for that worst case). Larger images are downscaled. 0 = no cap.
IMG_MAX_PIXELS=${IMG_MAX_PIXELS:-4194304}
MEM_LIMIT=${MEM_LIMIT:-34g}
RESTART=${RESTART:-unless-stopped}

EXTRA="${EXTRA:-}"
[ "$TEXT_ONLY" = 1 ] && EXTRA="$EXTRA --language-model-only"
[ "$PREFIX_CACHE" = 0 ] && EXTRA="$EXTRA --no-enable-prefix-caching"
# VIDEO=0 keeps image input but disables video, so vLLM's startup profiling doesn't reserve
# activation memory for a worst-case video (which shrinks the KV cache).
[ "$VIDEO" = 0 ] && [ "$TEXT_ONLY" != 1 ] && EXTRA="$EXTRA --limit-mm-per-prompt={\"video\":0}"
[ "$KV_MEM_GIB" != 0 ] && EXTRA="$EXTRA --kv-cache-memory=$(python3 -c "print(int($KV_MEM_GIB*2**30))")"
[ "$IMG_MAX_PIXELS" != 0 ] && [ "$TEXT_ONLY" != 1 ] && \
  EXTRA="$EXTRA --mm-processor-kwargs={\"size\":{\"longest_edge\":$IMG_MAX_PIXELS,\"shortest_edge\":65536}}"

if [ -z "${SPEC+x}" ]; then
  DRAFTER=${DRAFTER-Qwen4-35B-A3B-Dflash2-FP8}
  if [ -n "$DRAFTER" ]; then
    SPEC='{"method":"dflash","model":"/models/'"$DRAFTER"'","num_speculative_tokens":7,"kv_cache_dtype":"'"$DRAFT_KV"'","attention_backend":"TRITON_ATTN","draft_sample_method":"greedy"}'
  else
    SPEC=
  fi
fi

C=$(NAME="$NAME" MODEL="$MODEL" GPUS="$GPUS" HOST="$HOST" PORT="$PORT" \
    MAXLEN="$MAXLEN" MAXSEQS="$MAXSEQS" CHUNK="$CHUNK" GPU_UTIL="$GPU_UTIL" \
    SPEC="$SPEC" EXTRA="$EXTRA" DRY_RUN=1 "$HERE/serve.sh")

DOCKER_EXTRA=""
[ "$MEM_LIMIT" != 0 ] && DOCKER_EXTRA="$DOCKER_EXTRA --memory=$MEM_LIMIT --memory-swap=$MEM_LIMIT"
[ -n "$RESTART" ] && [ "$RESTART" != "no" ] && DOCKER_EXTRA="$DOCKER_EXTRA --restart $RESTART"
if [ -n "$DOCKER_EXTRA" ]; then
  C=$(sed "s/^docker run /docker run$DOCKER_EXTRA /" <<<"$C")
fi

if [ -n "${DRY_RUN:-}" ]; then
  printf '%s\n' "$C"
  exit 0
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
bash -c "$C" >/dev/null
echo "launched: NAME=$NAME MODEL=$MODEL MAXLEN=$MAXLEN MAXSEQS=$MAXSEQS CHUNK=$CHUNK GPU_UTIL=$GPU_UTIL KV_MEM_GIB=$KV_MEM_GIB TEXT_ONLY=$TEXT_ONLY PREFIX_CACHE=$PREFIX_CACHE DRAFT_KV=$DRAFT_KV"

if [ "${WAIT:-0}" = 1 ]; then
  for _ in $(seq 1 150); do
    s=$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null || echo gone)
    if [ "$s" != running ]; then echo "STATUS: exited"; break; fi
    if docker logs "$NAME" 2>&1 | grep -q "Application startup complete"; then echo "STATUS: ready"; break; fi
    sleep 8
  done
  docker logs "$NAME" 2>&1 | grep -o -E "Setting attention block size to [0-9]+ tokens|kv cache group sizes \([0-9, ]+\)|Available KV cache memory: [0-9.]+ GiB|GPU KV cache size: [0-9,]+ tokens|estimated maximum model length is [0-9]+|Graph capturing finished in [0-9]+ secs, took [0-9.]+ GiB|Model loading took [0-9.]+ GiB" | sort -u
  docker logs "$NAME" 2>&1 | grep -E "^(\(EngineCore.*\) )?ERROR|Error:" | grep -v -E "estimated maximum" | tail -3 | cut -c1-240
fi
