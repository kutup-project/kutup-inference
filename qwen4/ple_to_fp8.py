#!/usr/bin/env python3
"""Make a copy of a Qwen4 checkpoint whose PLE n-gram table is FP8 (e4m3fn, one global scale).

vLLM's Qwen4Exp loader (Qwen4ExpPLEFp8EmbeddingMethod) reads such a table when the text config has
`ple_embedding_dtype: "float8_e4m3fn"` and the checkpoint carries `<...>.ngram_embedding.weight_scale`
(float32, shape [1]); it dequantizes rows as `fp8 * weight_scale`. This halves the host-RAM table
(~40 GB BF16 -> ~20 GB). The source directory is only read; untouched files are reflink-copied.

  python3 ple_to_fp8.py SRC DST --check     # round-trip error on the first PLE shard, writes nothing
  python3 ple_to_fp8.py SRC DST             # full conversion
"""
import argparse, json, os, re, shutil, subprocess, sys, time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448
PLE_RE = re.compile(r"^(.*\.ngram_embedding)\.shard_(\d+)\.weight$")


def load_index(src):
    with open(os.path.join(src, "model.safetensors.index.json")) as f:
        return json.load(f)


def ple_keys(index):
    keys = sorted((k for k in index["weight_map"] if PLE_RE.match(k)),
                  key=lambda k: int(PLE_RE.match(k).group(2)))
    prefixes = {PLE_RE.match(k).group(1) for k in keys}
    if len(prefixes) != 1:
        sys.exit(f"expected one PLE table, found prefixes {sorted(prefixes)}")
    return keys, prefixes.pop()


def get(src, fname, key):
    with safe_open(os.path.join(src, fname), framework="pt") as f:
        return f.get_tensor(key)


def quantize(w, scale):
    return (w.float() / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8)


def global_amax(src, index, keys):
    amax = 0.0
    t0 = time.time()
    for i, k in enumerate(keys):
        w = get(src, index["weight_map"][k], k)
        amax = max(amax, w.float().abs().max().item())
        if i % 16 == 0:
            print(f"  amax pass {i + 1}/{len(keys)}  amax={amax:.6g}  {time.time() - t0:.0f}s", flush=True)
    return amax


def check(src, index, keys):
    k = keys[0]
    w = get(src, index["weight_map"][k], k).float()
    amax = w.abs().max().item()
    scale = amax / FP8_MAX
    rt = quantize(w, scale).float() * scale
    err = (rt - w).norm() / w.norm()
    cos = torch.nn.functional.cosine_similarity(rt, w, dim=1)
    nz = w != 0
    underflow = ((rt == 0) & nz).float().sum() / nz.float().sum()
    print(f"{k}: shape={tuple(w.shape)} amax={amax:.6g} absmean={w.abs().mean():.6g}")
    print(f"  shard-local scale: rel L2 err={err:.4%}  row cosine min={cos.min():.5f} mean={cos.mean():.6f}"
          f"  nonzero->0 underflow={underflow:.4%}")


def convert(src, dst, index, keys, prefix):
    if os.path.exists(dst):
        sys.exit(f"{dst} already exists; remove it first")
    amax = global_amax(src, index, keys)
    scale = amax / FP8_MAX
    print(f"global amax={amax:.6g}  scale={scale:.6g}", flush=True)

    tmp = dst + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    ple_files = sorted({index["weight_map"][k] for k in keys})
    for name in sorted(os.listdir(src)):
        p = os.path.join(src, name)
        if name in ple_files or name in ("model.safetensors.index.json", "config.json") \
                or name.startswith(".") or not os.path.isfile(p):
            continue
        subprocess.run(["cp", "--reflink=auto", p, os.path.join(tmp, name)], check=True)

    keyset = set(keys)
    t0 = time.time()
    for n, fname in enumerate(ple_files):
        out = {}
        with safe_open(os.path.join(src, fname), framework="pt") as f:
            meta = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                out[k] = quantize(t, scale) if k in keyset else t
        save_file(out, os.path.join(tmp, fname), metadata=meta)
        del out
        print(f"  wrote {fname} ({n + 1}/{len(ple_files)})  {time.time() - t0:.0f}s", flush=True)

    scale_key = prefix + ".weight_scale"
    scale_file = "model-ple-fp8-scale.safetensors"
    save_file({scale_key: torch.tensor([scale], dtype=torch.float32)}, os.path.join(tmp, scale_file),
              metadata={"format": "pt"})

    index = json.loads(json.dumps(index))
    index["weight_map"][scale_key] = scale_file
    total = 0
    for fname in set(index["weight_map"].values()):
        with safe_open(os.path.join(tmp, fname), framework="pt") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                numel = 1
                for d in sl.get_shape():
                    numel *= d
                total += numel * {"F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1,
                                  "I32": 4, "I64": 8, "F64": 8, "BOOL": 1}.get(sl.get_dtype(), 2)
    index.setdefault("metadata", {})["total_size"] = total
    with open(os.path.join(tmp, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)

    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    (cfg["text_config"] if "text_config" in cfg else cfg)["ple_embedding_dtype"] = "float8_e4m3fn"
    with open(os.path.join(tmp, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    os.rename(tmp, dst)
    print(f"done: {dst}  total_size={total / 1e9:.1f} GB  scale_key={scale_key}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    index = load_index(a.src)
    keys, prefix = ple_keys(index)
    print(f"{len(keys)} PLE shards under {prefix}")
    if a.check:
        check(a.src, index, keys)
    else:
        convert(a.src, a.dst, index, keys, prefix)


if __name__ == "__main__":
    main()
