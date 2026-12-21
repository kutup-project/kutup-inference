#!/usr/bin/env python3
"""Quantize a DFlash-2 drafter (BF16) -> Quark OCP-MXFP4 (group_size=32, E8M0).

Quantizes fc + all N layers' attention (q/k/v/o_proj) and MLP (gate/up/down_proj)
weights to packed OCP MXFP4 while keeping attention_conv, mlp_conv,
candidate_selector, codebooks, norms, and KV cache in exact BF16.
"""
import argparse
import glob
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_MAX = 6.0
GROUP = 32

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


def quantize_mxfp4(w: torch.Tensor, chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor, float]:
    n, k = w.shape
    assert k % GROUP == 0, f"K={k} not divisible by {GROUP}"
    packed_parts, scale_parts = [], []
    err_sq = 0.0
    norm_sq = 0.0
    grid = E2M1.to(w.device)
    for i in range(0, n, chunk):
        wf = w[i : i + chunk].float()
        rows = wf.shape[0]
        wb = wf.reshape(rows, k // GROUP, GROUP)
        amax = wb.abs().amax(-1)
        exp = torch.where(amax > 0, torch.floor(torch.log2(amax)) - 2.0, torch.zeros_like(amax))
        exp = exp.clamp(-127, 127)
        scale = torch.exp2(exp)
        v = wb / scale.unsqueeze(-1)
        sign = torch.signbit(v)
        mag = v.abs().clamp(max=E2M1_MAX)
        d = (mag.unsqueeze(-1) - grid).abs()
        code = d.argmin(-1).to(torch.uint8)
        tie = (d.min(-1).values.unsqueeze(-1) == d).sum(-1) > 1
        if tie.any():
            even = (code // 2) * 2
            code = torch.where(tie, even.to(torch.uint8), code)
        code_full = code | (sign.to(torch.uint8) << 3)
        # Dequantize for relL2 error reporting
        recon = torch.where(sign, -grid[code.long()], grid[code.long()]) * scale.unsqueeze(-1)
        err_sq += float((wb - recon).pow(2).sum())
        norm_sq += float(wb.pow(2).sum())

        code_2d = code_full.reshape(rows, k)
        packed = (code_2d[:, 0::2] | (code_2d[:, 1::2] << 4)).contiguous()
        e8m0 = (exp + 127).to(torch.uint8).contiguous()
        packed_parts.append(packed)
        scale_parts.append(e8m0)
    rel = (err_sq**0.5) / max(norm_sq**0.5, 1e-12)
    return torch.cat(packed_parts, dim=0), torch.cat(scale_parts, dim=0), rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)

    for entry in os.listdir(args.src):
        if entry.endswith(".safetensors") or entry in ("config.json", "model.safetensors.index.json"):
            continue
        sp = os.path.join(args.src, entry)
        dp = os.path.join(args.dst, entry)
        if os.path.isfile(sp):
            shutil.copy2(sp, dp)

    st_files = sorted(glob.glob(os.path.join(args.src, "*.safetensors")))
    assert len(st_files) == 1, f"Expected 1 safetensors file, got {st_files}"

    out_tensors: dict[str, torch.Tensor] = {}
    rels = []
    excluded_modules = []

    with safe_open(st_files[0], framework="pt", device="cpu") as sf:
        for k in sorted(sf.keys()):
            t = sf.get_tensor(k)
            if should_quantize(k):
                packed, e8m0, rel = quantize_mxfp4(t.to(args.device))
                out_tensors[k] = packed.cpu()
                out_tensors[k[: -len(".weight")] + ".weight_scale"] = e8m0.cpu()
                rels.append((k, rel))
            else:
                out_tensors[k] = t
                if k.endswith(".weight") and t.dim() == 2:
                    mod = k[: -len(".weight")]
                    excluded_modules.append(mod)
                    excluded_modules.append("model." + mod)

    for extra in [
        "lm_head",
        "model.lm_head",
        "re:.*kernel_projection$",
        "re:.*hidden_projection$",
        "re:.*lm_head$",
        "candidate_selector.hidden_projection",
        "model.candidate_selector.hidden_projection",
    ]:
        if extra not in excluded_modules:
            excluded_modules.append(extra)
    excluded_modules = sorted(set(excluded_modules))

    save_file(out_tensors, os.path.join(args.dst, os.path.basename(st_files[0])), metadata={"format": "pt"})

    with open(os.path.join(args.src, "config.json")) as f:
        cfg = json.load(f)

    cfg["quantization_config"] = {
        "algo_config": None,
        "exclude": excluded_modules,
        "export": {
            "kv_cache_group": [],
            "min_kv_scale": 0.0,
            "pack_method": "reorder",
            "weight_format": "real_quantized",
            "weight_merge_groups": None,
        },
        "global_quant_config": {
            "bias": None,
            "output_tensors": None,
            "target_device": None,
            "input_tensors": {
                "block_size": None,
                "ch_axis": -1,
                "dtype": "fp4",
                "enable_buffer_reuse": False,
                "group_size": 32,
                "is_dynamic": True,
                "is_scale_quant": False,
                "max_input_numel": 4194304,
                "mx_element_dtype": None,
                "observer_cls": "PerBlockMXObserver",
                "qscheme": "per_group",
                "round_method": "half_even",
                "scale_calculation_mode": "even",
                "scale_format": "e8m0",
                "scale_type": "float",
                "symmetric": None,
            },
            "weight": {
                "block_size": None,
                "ch_axis": -1,
                "dtype": "fp4",
                "enable_buffer_reuse": False,
                "group_size": 32,
                "is_dynamic": False,
                "is_scale_quant": False,
                "max_input_numel": 4194304,
                "mx_element_dtype": None,
                "observer_cls": "PerBlockMXObserver",
                "qscheme": "per_group",
                "round_method": "half_even",
                "scale_calculation_mode": "even",
                "scale_format": "e8m0",
                "scale_type": "float",
                "symmetric": None,
            },
        },
        "kv_cache_post_rope": False,
        "kv_cache_quant_config": {},
        "layer_quant_config": {},
        "layer_type_quant_config": {},
        "quant_method": "quark",
        "quant_mode": "eager_mode",
        "softmax_quant_spec": None,
        "version": "0.13+kutup-dflash2-mxfp4",
    }

    with open(os.path.join(args.dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    mean_rel = sum(r for _, r in rels) / max(len(rels), 1)
    max_rel = max((r for _, r in rels), default=0.0)
    print(f"Quantized {len(rels)} DFlash2 linear layers to OCP-MXFP4 -> {args.dst}")
    print(f"Mean relL2 = {mean_rel:.5f}, Max relL2 = {max_rel:.5f}")
    print(f"Excluded ({len(excluded_modules)}): {excluded_modules[:8]} ...")


if __name__ == "__main__":
    main()
