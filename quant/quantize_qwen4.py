#!/usr/bin/env python3
"""Quantize Qwen4-35B-A3B (or abliterated derivatives) with AMD Quark file-to-file.

Schemes:
  - mxfp4-fp8attn-bf16ple (recommended): MXFP4 MoE experts + FP8 E4M3 linear/self attention + BF16 PLE
  - mxfp4-fp8attn-fp8ple:                MXFP4 MoE experts + FP8 E4M3 attention + FP8 PLE
  - mxfp4:                               MXFP4 MoE experts only (BF16 attention + BF16 PLE)
"""
import argparse
import datetime
import json
import shutil
import time
from pathlib import Path

BASE_EXCLUDE = [
    "lm_head",
    "*mlp.gate",
    "*shared_expert_gate*",
    "mtp.*",
    "model.visual.*",
    "*hyper_connection*",
]

AUX_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "LICENSE",
    ".gitattributes",
)


def main() -> None:
    from quark.torch import LLMTemplate, ModelQuantizer
    from quark.torch.quantization.config.config import FP8E4M3PerChannelSpec, QLayerConfig
    from quark.torch.quantization.weight_convert import SplitFusedExperts, WeightConverter

    ap = argparse.ArgumentParser(description="Quantize Qwen4-35B-A3B with AMD Quark.")
    ap.add_argument("--src", required=True, type=Path, help="Input BF16 checkpoint directory")
    ap.add_argument("--dst", required=True, type=Path, help="Output quantized directory")
    ap.add_argument(
        "--scheme",
        choices=("mxfp4-fp8attn-bf16ple", "mxfp4-fp8attn-fp8ple", "mxfp4"),
        default="mxfp4-fp8attn-bf16ple",
    )
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    exclude = list(BASE_EXCLUDE)
    layer_quant_config = {}

    fp8_cfg = QLayerConfig(
        weight=FP8E4M3PerChannelSpec(ch_axis=0, is_dynamic=False).to_quantization_spec(),
        input_tensors=FP8E4M3PerChannelSpec(ch_axis=-1, is_dynamic=True).to_quantization_spec(),
    )

    if args.scheme == "mxfp4":
        exclude.extend(["*ple.*", "*linear_attn.*", "*self_attn.*"])
    else:
        layer_quant_config.update(
            {
                "*self_attn.q_proj": fp8_cfg,
                "*self_attn.k_proj": fp8_cfg,
                "*self_attn.v_proj": fp8_cfg,
                "*self_attn.o_proj": fp8_cfg,
                "*linear_attn.in_proj_qkv": fp8_cfg,
                "*linear_attn.in_proj_z": fp8_cfg,
                "*linear_attn.out_proj": fp8_cfg,
            }
        )
        if args.scheme == "mxfp4-fp8attn-bf16ple":
            exclude.append("*ple.*")
        else:
            layer_quant_config["*ple.*"] = fp8_cfg

    template = LLMTemplate(
        model_type="qwen4_moe",
        kv_layers_name=["*self_attn.k_proj", "*self_attn.v_proj"],
        q_layer_name="*self_attn.q_proj",
        exclude_layers_name=exclude,
        f2f_weight_converters=[
            WeightConverter(
                "gate_up_proj",
                ["gate_proj.weight", "up_proj.weight"],
                operations=[SplitFusedExperts(split_axis=0)],
            ),
            WeightConverter(
                "down_proj",
                ["down_proj.weight"],
                operations=[SplitFusedExperts(split_axis=0)],
            ),
        ],
    )
    LLMTemplate.register_template(template)

    quant_config = template.get_config(scheme="mxfp4", exclude_layers=exclude)
    quant_config.layer_quant_config = layer_quant_config

    args.dst.mkdir(parents=True, exist_ok=True)
    print(f"[kutup-quant] Qwen4 ({args.scheme}): {args.src} -> {args.dst}", flush=True)
    quantizer = ModelQuantizer(quant_config)
    quantizer.direct_quantize_checkpoint(
        pretrained_model_path=str(args.src),
        save_path=str(args.dst),
        weight_converters=template.f2f_weight_converters,
        device=args.device,
    )

    for name in AUX_FILES:
        sp, dp = args.src / name, args.dst / name
        if sp.is_file() and not dp.exists():
            shutil.copy2(sp, dp)

    elapsed = time.time() - t0
    manifest = {
        "family": "qwen4",
        "scheme": args.scheme,
        "source": str(args.src),
        "exclude": exclude,
        "elapsed_seconds": round(elapsed, 1),
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (args.dst / "kutup_quant_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[kutup-quant] Done ({args.scheme}) in {elapsed / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
