#!/usr/bin/env bash
# fetch_so.sh TAG OUTDIR : stream vllm/vllm-openai-rocm:TAG layers, extract only vllm's four _C*.so files
set -euo pipefail
TAG=$1; OUT=$2; R=vllm/vllm-openai-rocm
T=$(curl -s "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$R:pull" | python3 -I -c 'import sys,json;print(json.load(sys.stdin)["token"])')
H=(-H "Authorization: Bearer $T")
IDX=$(curl -s "${H[@]}" -H "Accept: application/vnd.oci.image.index.v1+json" https://registry-1.docker.io/v2/$R/manifests/$TAG)
DG=$(python3 -I -c 'import sys,json; d=json.loads(sys.argv[1]); print([m["digest"] for m in d["manifests"] if m.get("platform",{}).get("architecture")=="amd64"][0])' "$IDX")
LAYERS=$(curl -s "${H[@]}" -H "Accept: application/vnd.oci.image.manifest.v1+json" https://registry-1.docker.io/v2/$R/manifests/$DG | python3 -I -c 'import sys,json; d=json.load(sys.stdin); [print(l["digest"]) for l in reversed(d["layers"]) if l["size"]>50_000_000]')
mkdir -p "$OUT"
for d in $LAYERS; do
  F=$(curl -sL "${H[@]}" https://registry-1.docker.io/v2/$R/blobs/$d | tar --zstd -t 2>/dev/null | grep -E "dist-packages/vllm/(_C|_C_stable_libtorch|_moe_C_stable_libtorch|_rocm_C)\.abi3\.so$" || true)
  [ -z "$F" ] && continue
  N=$(head -1 <<<"$F" | tr / '\n' | grep -c .); N=$((N-1))
  curl -sL "${H[@]}" https://registry-1.docker.io/v2/$R/blobs/$d | tar --zstd -x -C "$OUT" --strip-components=$N $F
  echo "extracted from layer $d"; ls -la "$OUT"; exit 0
done
echo "not found"; exit 1
