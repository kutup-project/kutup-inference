#!/usr/bin/env python3
"""Build Qwen4-35B-A3B-Quark-MXFP4-FP8Attn (+ calibrated QSA FP8 KV scales).

Starts from the existing Qwen4-35B-A3B-Quark-MXFP4 checkpoint (where all 130 GDN+QSA
attention projections are still original BF16):
  - Hardlinks the 28 unchanged safetensors shards (instant, ~0 extra disk!)
  - Rewrites only the 5 shards containing GDN (in_proj_qkv, in_proj_z, out_proj) and
    QSA (q_proj, k_proj, v_proj, o_proj) weights to Quark per-channel FP8 E4M3
    (weight: F8_E4M3, weight_scale: F32 [N], dynamic per-token FP8 activations)
  - Keeps GDN in_proj_a/b, QSA indexer.index_qk_proj, HC, MoE router, shared_expert_gate,
    PLE, and lm_head in exact BF16, and keeps all MoE routed + shared experts in MXFP4
  - Embeds calibrated FP32 scalar k_proj.output_scale & v_proj.output_scale for all 10 QSA
    layers from --kv-scales JSON (if provided) and configures Quark export.kv_cache_group.
"""
import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = 448.0

TARGET_SUFFIXES = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
)


def is_target_attn_weight(key: str) -> bool:
    return key.startswith("model.language_model.layers.") and key.endswith(TARGET_SUFFIXES)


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
    ap.add_argument("--src", default="/models/Qwen4-35B-A3B-Quark-MXFP4")
    ap.add_argument("--dst", default="/models/Qwen4-35B-A3B-Quark-MXFP4-FP8Attn")
    ap.add_argument("--kv-scales", default="", help="Optional calibrated QSA KV scales JSON")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)

    kv_scales = {}
    if args.kv_scales and os.path.isfile(args.kv_scales):
        with open(args.kv_scales) as f:
            kv_scales = json.load(f)
        print(f"Loaded calibrated QSA KV scales for {len(kv_scales)} layers from {args.kv_scales}")

    # Copy small metadata / tokenizer files
    for entry in os.listdir(args.src):
        if entry.endswith(".safetensors") or entry in ("config.json", "model.safetensors.index.json"):
            continue
        sp = os.path.join(args.src, entry)
        dp = os.path.join(args.dst, entry)
        if os.path.isfile(sp):
            shutil.copy2(sp, dp)

    with open(os.path.join(args.src, "model.safetensors.index.json")) as f:
        index = json.load(f)
    wm = dict(index["weight_map"])

    # Determine which shards contain target attention weights
    affected_shards = sorted(set(wm[k] for k in wm if is_target_attn_weight(k)))
    all_shards = sorted(set(wm.values()))
    print(f"Affected shards: {len(affected_shards)}/{len(all_shards)} -> {affected_shards}")

    # Hardlink unchanged shards (instant, zero extra disk!)
    for shard in all_shards:
        if shard in affected_shards:
            continue
        sp = os.path.join(args.src, shard)
        dp = os.path.join(args.dst, shard)
        if os.path.exists(dp):
            os.unlink(dp)
        os.link(sp, dp)

    # Rewrite affected shards with FP8 attention weights + scales (+ KV output_scales)
    quantized_modules = set()
    rels = []
    new_wm = dict(wm)

    # Map each QSA layer's k_proj/v_proj shard so output_scale lives in the same shard
    for shard in affected_shards:
        sp = os.path.join(args.src, shard)
        dp = os.path.join(args.dst, shard)
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(sp, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                if is_target_attn_weight(k):
                    wq, sc, rel = quantize_per_channel_fp8(t)
                    out_tensors[k] = wq
                    sc_key = k[:-len(".weight")] + ".weight_scale"
                    out_tensors[sc_key] = sc
                    new_wm[sc_key] = shard
                    quantized_modules.add(k[:-len(".weight")])
                    rels.append((k, rel))

                    # Attach calibrated FP8 KV cache output_scale right next to k_proj / v_proj
                    if kv_scales and (k.endswith(".self_attn.k_proj.weight") or k.endswith(".self_attn.v_proj.weight")):
                        # model.language_model.layers.{L}.self_attn.{k,v}_proj.weight
                        lid = k.split(".")[3]
                        if lid in kv_scales:
                            is_k = k.endswith(".k_proj.weight")
                            sv = kv_scales[lid]["k_scale" if is_k else "v_scale"]
                            os_key = k[:-len(".weight")] + ".output_scale"
                            out_tensors[os_key] = torch.tensor(sv, dtype=torch.float32)
                            new_wm[os_key] = shard
                else:
                    out_tensors[k] = t

        if os.path.exists(dp):
            os.unlink(dp)
        save_file(out_tensors, dp)
        print(f"  wrote {shard} ({len(out_tensors)} tensors)")

    # Update index
    total_size = sum(os.path.getsize(os.path.join(args.dst, s)) for s in all_shards)
    new_index = {
        "metadata": {"total_size": total_size},
        "weight_map": new_wm,
    }
    with open(os.path.join(args.dst, "model.safetensors.index.json"), "w") as f:
        json.dump(new_index, f, indent=2)

    # Update config.json
    with open(os.path.join(args.src, "config.json")) as f:
        cfg = json.load(f)
    qc = cfg["quantization_config"]

    # Remove quantized attention modules from exclude
    old_excl = qc.get("exclude", [])
    new_excl = [m for m in old_excl if m not in quantized_modules]
    removed = len(old_excl) - len(new_excl)
    qc["exclude"] = new_excl

    def make_fp8_cfg(with_kv_output_scale: bool = False) -> dict:
        out_spec = (
            {
                "dtype": "fp8_e4m3",
                "is_dynamic": False,
                "qscheme": "per_tensor",
                "symmetric": True,
                "round_method": "half_even",
                "scale_type": "float",
            }
            if with_kv_output_scale
            else None
        )
        return {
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
            "output_tensors": out_spec,
            "bias": None,
        }

    layer_qcfg = dict(qc.get("layer_quant_config") or {})
    for pat in (
        "*linear_attn.in_proj_qkv",
        "*linear_attn.in_proj_z",
        "*linear_attn.out_proj",
        "*self_attn.q_proj",
        "*self_attn.o_proj",
    ):
        layer_qcfg[pat] = make_fp8_cfg(with_kv_output_scale=False)

    has_kv = bool(kv_scales)
    layer_qcfg["*self_attn.k_proj"] = make_fp8_cfg(with_kv_output_scale=has_kv)
    layer_qcfg["*self_attn.v_proj"] = make_fp8_cfg(with_kv_output_scale=has_kv)
    qc["layer_quant_config"] = layer_qcfg

    if has_kv:
        qc["export"]["kv_cache_group"] = ["*self_attn.k_proj", "*self_attn.v_proj"]
        qc["kv_cache_post_rope"] = True

    with open(os.path.join(args.dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(
        f"\nQuantized {len(rels)} attention projections (removed {removed} from exclude), "
        f"mean relL2={sum(r for _, r in rels)/len(rels):.5f}, max relL2={max(r for _, r in rels):.5f}"
    )
    print(f"Calibrated KV scales embedded: {len(kv_scales)} QSA layers")
    print(f"Output checkpoint ready -> {args.dst}")


if __name__ == "__main__":
    main()
