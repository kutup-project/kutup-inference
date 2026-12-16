#!/usr/bin/env bash
# Runs inside vllm/vllm-openai-rocm:v0.35.0 (started by qwen4/serve.sh):
#   1. Build Radiance gfx1201 HIP modules (radiance_mxfp4_fp8.so + r4d.so) once per image
#   2. Install gfx1201-compiled vLLM C++/HIP extensions (_C*.so)
#   3. Apply and verify the Radiance qwen4 overlay (including Qwen4 DFlash2 & QSA fixes)
#   4. Exec `vllm serve`
set -euo pipefail
SP=$(python3 -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
echo "[radiance-qwen4] site-packages: $SP"
export ROCM_PATH="${ROCM_PATH:-${SDK_DEV:-/opt/rocm}}"

if [ ! -f /build/radiance_mxfp4_fp8.so ]; then
  echo "[radiance-qwen4] building radiance_mxfp4_fp8.so (gfx1201)"
  ( cd /build && hipcc -O3 -w -std=c++17 -fPIC -shared --offload-arch=gfx1201 $(python3 -m pybind11 --includes) \
      /patches/radiance_mxfp4_fp8.hip -o /build/radiance_mxfp4_fp8.so.tmp && mv radiance_mxfp4_fp8.so.tmp radiance_mxfp4_fp8.so )
fi
if [ ! -f /build/radiance_mxfp4_moe.so ] || [ /patches/radiance_mxfp4_moe.hip -nt /build/radiance_mxfp4_moe.so ]; then
  echo "[radiance-qwen4] building radiance_mxfp4_moe.so (gfx1201)"
  ( cd /build && hipcc -O3 -w -std=c++17 -fPIC -shared --offload-arch=gfx1201 $(python3 -m pybind11 --includes) \
      /patches/radiance_mxfp4_moe.hip -o /build/radiance_mxfp4_moe.so.tmp && mv radiance_mxfp4_moe.so.tmp radiance_mxfp4_moe.so )
fi
if [ ! -f /build/radiance_qwen4_hc.so ] || [ /patches/radiance_qwen4_hc.hip -nt /build/radiance_qwen4_hc.so ]; then
  echo "[radiance-qwen4] building radiance_qwen4_hc.so (gfx1201)"
  ( cd /build && hipcc -O3 -w -std=c++17 -fPIC -shared --offload-arch=gfx1201 $(python3 -m pybind11 --includes) \
      /patches/radiance_qwen4_hc.hip -o /build/radiance_qwen4_hc.so.tmp && mv radiance_qwen4_hc.so.tmp radiance_qwen4_hc.so )
fi
if [ ! -f /build/radiance_qsa.so ] || [ /patches/radiance_qsa.hip -nt /build/radiance_qsa.so ]; then
  echo "[radiance-qwen4] building radiance_qsa.so (gfx1201)"
  ( cd /build && hipcc -O3 -w -std=c++17 -fPIC -shared --offload-arch=gfx1201 $(python3 -m pybind11 --includes) \
      /patches/radiance_qsa.hip -o /build/radiance_qsa.so.tmp && mv radiance_qsa.so.tmp radiance_qsa.so )
fi
if [ ! -f /build/radiance_fp8_gemm.so ] || [ /patches/radiance_fp8_gemm.hip -nt /build/radiance_fp8_gemm.so ]; then
  echo "[radiance-qwen4] building radiance_fp8_gemm.so (gfx1201)"
  ( cd /build && hipcc -O3 -w -std=c++17 -fPIC -shared --offload-arch=gfx1201 $(python3 -m pybind11 --includes) \
      /patches/radiance_fp8_gemm.hip -o /build/radiance_fp8_gemm.so.tmp && mv radiance_fp8_gemm.so.tmp radiance_fp8_gemm.so )
fi
if [ ! -f /build/r4d.so ]; then
  echo "[radiance-qwen4] building r4d.so from /r4d-src (gfx1201)"
  rm -rf /build/r4d-src && cp -r /r4d-src /build/r4d-src
  ( cd /build/r4d-src && rm -f ./*.o r4d.so && GFX_ARCH=gfx1201 OUT=/build/r4d.so.tmp ./build.sh && mv /build/r4d.so.tmp /build/r4d.so )
fi
cp /build/radiance_mxfp4_fp8.so /build/radiance_mxfp4_moe.so /build/radiance_qwen4_hc.so /build/radiance_qsa.so /build/radiance_fp8_gemm.so /build/r4d.so "$SP"/

# Stage read-only pre-tuned gfx1201 prefill TunableOp CSV for each TP rank
if [ -f /overlay/tunableop_gfx1201_qwen4.csv ]; then
  for r in 0 1 2 3; do
    cp /overlay/tunableop_gfx1201_qwen4.csv "/tmp/tunableop_qwen4${r}.csv"
  done
fi

# Install gfx1201-enabled vLLM C++/HIP extensions only if the base image omits gfx1201
if ! grep -qa gfx1201 "$SP/vllm/_C.abi3.so"; then
  for so in _C.abi3.so _C_stable_libtorch.abi3.so _moe_C_stable_libtorch.abi3.so _rocm_C.abi3.so; do
    if [ -f "/gfx1201-so/$so" ]; then
      cp "/gfx1201-so/$so" "$SP/vllm/$so"
    fi
  done
fi

cd /
python3 /overlay/apply_overlay.py | grep -v '^  \(BASE\|NEW\) ' || true
python3 /overlay/verify_overlay.py
if [ "${PREPARE_ONLY:-0}" = 1 ]; then echo "[radiance-qwen4] prepared, no serve"; exit 0; fi

ARGS=()
[ -n "${MAXLEN:-}" ] && ARGS+=(--max-model-len "$MAXLEN")
[ -n "${MAMBA_SSM_DTYPE:-}" ] && ARGS+=(--mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype "$MAMBA_SSM_DTYPE")
[ -n "${KV_MEM:-}" ] && ARGS+=(--kv-cache-memory-bytes "$KV_MEM")
[ -n "${SPEC:-}" ] && ARGS+=(--speculative-config "$SPEC")
[ "${TOOLS:-1}" = 1 ] && ARGS+=(--enable-auto-tool-choice --tool-call-parser qwen4)
# shellcheck disable=SC2086
exec vllm serve "/models/$MODEL" --served-model-name $SERVED_NAMES \
  --host "$HOST" --port "$PORT" \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-num-seqs "$MAXSEQS" \
  --max-num-batched-tokens "$CHUNK" \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --reasoning-parser qwen4 \
  "${ARGS[@]}" ${EXTRA:-}
