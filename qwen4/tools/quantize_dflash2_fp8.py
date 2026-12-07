#!/usr/bin/env python3
"""Quantize Qwen4-35B-A3B-Dflash2 (BF16) -> Qwen4-35B-A3B-Dflash2-FP8 (Quark per-channel FP8).

Quantizes fc + all 5 layers' attention (q/k/v/o_proj) and MLP (gate/up/down_proj) weights
to FP8 E4M3 (per-channel FP32 scale, dynamic per-token FP8 activations) while keeping
attention_conv, mlp_conv, candidate_selector, codebooks, norms, and KV cache in BF16.
"""
import argparse
import glob
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = 448.0

QUANT_SUFFIXES = (
    "fc.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def should_quantize(key: str) -> bool:
    return key == "fc.weight" or key.endswith(QUANT_SUFFIXES[1:])


def quantize_per_channel_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    wf = w.float()
    amax = wf.abs().amax(dim=1)
    scale = (amax / FP8_MAX).clamp(min=1e-12).to(torch.float32)
    wq = (wf / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    recon = wq.float() * scale[:, None]
    rel = float((wf - recon).norm() / wf.norm().clamp(min=1e-12))
    return wq, scale, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/aa/_e/inference/models/Qwen4-35B-A3B-Dflash2")
    ap.add_argument("--dst", default="/home/aa/_e/inference/models/Qwen4-35B-A3B-Dflash2-FP8")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)

    # Copy non-safetensors files
    for entry in os.listdir(args.src):
        if entry.endswith(".safetensors") or entry == "config.json" or entry == "model.safetensors.index.json":
            continue
        sp = os.path.join(args.src, entry)
        dp = os.path.join(args.dst, entry)
        if os.path.isfile(sp):
            shutil.copy2(sp, dp)

    # Quantize safetensors
    st_files = sorted(glob.glob(os.path.join(args.src, "*.safetensors")))
    assert len(st_files) == 1, f"Expected 1 safetensors file, got {st_files}"

    out_tensors: dict[str, torch.Tensor] = {}
    rels = []
    excluded_modules = []
    n_layers = 0

    with safe_open(st_files[0], framework="pt", device="cpu") as sf:
        for k in sorted(sf.keys()):
            t = sf.get_tensor(k)
            if should_quantize(k):
                wq, sc, rel = quantize_per_channel_fp8(t)
                out_tensors[k] = wq
                out_tensors[k[:-len(".weight")] + ".weight_scale"] = sc
                rels.append((k, rel))
            else:
                out_tensors[k] = t
                if k.endswith(".weight") and t.dim() == 2:
                    mod = k[:-len(".weight")]
                    excluded_modules.append(mod)
                    excluded_modules.append("model." + mod)
            if k.startswith("layers."):
                idx = int(k.split(".")[1])
                n_layers = max(n_layers, idx + 1)

    # Also exclude lm_head / norms / convs explicitly (both prefixed and unprefixed)
    for extra in [
        "lm_head", "model.lm_head",
        "re:.*kernel_projection$", "re:.*hidden_projection$", "re:.*lm_head$",
        "candidate_selector.hidden_projection", "model.candidate_selector.hidden_projection",
    ]:
        if extra not in excluded_modules:
            excluded_modules.append(extra)
    excluded_modules = sorted(set(excluded_modules))

    save_file(out_tensors, os.path.join(args.dst, os.path.basename(st_files[0])))

    with open(os.path.join(args.src, "config.json")) as f:
        cfg = json.load(f)

    fp8_spec = {
        "weight": {
            "dtype": "fp8_e4m3",
            "is_dynamic": False,
            "qscheme": "per_channel",
            "ch_axis": 0,
            "symmetric": True,
            "round_method": "half_even",
            "scale_type": "float",
        },
        "input_tensors": {
            "dtype": "fp8_e4m3",
            "is_dynamic": True,
            "qscheme": "per_channel",
            "ch_axis": -1,
            "symmetric": True,
            "round_method": "half_even",
            "scale_type": "float",
        },
        "output_tensors": None,
        "bias": None,
    }
    cfg["quantization_config"] = {
        "quant_method": "quark",
        "quant_mode": "eager_mode",
        "global_quant_config": fp8_spec,
        "layer_quant_config": {},
        "layer_type_quant_config": {},
        "kv_cache_quant_config": {},
        "exclude": excluded_modules,
        "export": {
            "kv_cache_group": [],
            "min_kv_scale": 0.0,
            "pack_method": "reorder",
            "weight_format": "real_quantized",
            "weight_merge_groups": None,
        },
    }
    with open(os.path.join(args.dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"Quantized {len(rels)} DFlash2 linear layers -> {args.dst}")
    print(f"Mean relL2 = {sum(r for _, r in rels)/len(rels):.5f}, Max relL2 = {max(r for _, r in rels):.5f}")
    print(f"Excluded ({len(excluded_modules)}): {excluded_modules[:8]} ...")


if __name__ == "__main__":
    main()
