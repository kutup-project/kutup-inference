#!/usr/bin/env python3
"""Quantize Meta Muse-Glimmer-1.5-30B (or abliterated derivatives) with AMD Quark.

Schemes:
  - awq-mxfp4      (recommended): layer-streamed 128-sample pileval AWQ MLP smoothing + OCP MXFP4
                   across all 52 language layers (~21.7 GiB; BF16 lm_head + vision tower).
  - mxfp4-fp8attn: fast file-to-file OCP MXFP4 MLP + per-channel/per-token FP8 E4M3 Attention
                   (~23.0 GiB; BF16 lm_head + vision tower).
"""
import argparse
import datetime
import json
import shutil
import time
from pathlib import Path

import torch

EXCLUDE = [
    "lm_head",
    "*vision_tower*",
    "*vision_adapter*",
    "*vision_projection*",
]

AUX_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "LICENSE",
    "NOTICE",
    "USAGE_POLICY.md",
    "GETTING_STARTED.md",
    ".gitattributes",
)


def copy_aux_files(src: Path, dst: Path) -> list[str]:
    copied = []
    for name in AUX_FILES:
        sp = src / name
        dp = dst / name
        if sp.is_file() and not dp.exists():
            shutil.copy2(sp, dp)
            copied.append(name)
    return copied


def write_manifest(dst: Path, args: argparse.Namespace, elapsed_s: float) -> None:
    manifest = {
        "family": "muse-glimmer",
        "scheme": args.scheme,
        "source": str(args.src),
        "calib_dataset": "pileval" if args.scheme == "awq-mxfp4" else None,
        "calib_samples": args.calib_samples if args.scheme == "awq-mxfp4" else 0,
        "exclude": EXCLUDE,
        "elapsed_seconds": round(elapsed_s, 1),
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (dst / "kutup_quant_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run_awq_mxfp4(src: Path, dst: Path, calib_samples: int, device_str: str) -> None:
    import quark.torch.algorithm.api as _algo_api
    from quark.torch import LLMTemplate, ModelQuantizer, export_safetensors
    from quark.torch.quantization.config.config import AWQConfig
    from quark.torch.utils.llm import (
        get_calib_dataloader,
        get_tokenizer,
        maybe_save_preprocessors,
        preprocess_for_quantization,
    )
    from transformers import MuseGlimmerForConditionalGeneration

    # Keep model on CPU after AWQ instead of attempting to move all 60 GB onto one 32 GB GPU.
    _algo_api.set_device_map = lambda model, device_map: model
    device = torch.device(device_str)

    print(f"[kutup-quant] Loading {src} onto CPU RAM (layer-streamed AWQ onto {device})...", flush=True)
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        str(src),
        dtype="auto",
        device_map=None,
        attn_implementation="sdpa",
    )
    model.eval()

    for m in model.modules():
        if any(True for _ in m.parameters(recurse=False)):
            m.to(device)
            break
    model.model.language_model.embed_tokens.to(device)
    if hasattr(model.model.language_model, "rotary_emb"):
        model.model.language_model.rotary_emb.to(device)
    model.model.language_model.layers[0].to(device)

    tokenizer = get_tokenizer(str(src), max_seq_len=512, trust_remote_code=True)
    calib_dataloader = get_calib_dataloader(
        dataset_name="pileval",
        tokenizer=tokenizer,
        batch_size=4,
        num_calib_data=calib_samples,
        seqlen=512,
        device=device,
    )

    preprocess_for_quantization(model)

    awq_cfg = AWQConfig(
        scaling_layers=[
            {
                "prev_op": "pre_feedforward_layernorm",
                "layers": ["mlp.gate_proj", "mlp.up_proj"],
                "inp": "mlp.gate_proj",
                "module2inspect": "mlp",
            },
            {
                "prev_op": "mlp.up_proj",
                "layers": ["mlp.down_proj"],
                "inp": "mlp.down_proj",
            },
        ],
        model_decoder_layers="model.language_model.layers",
    )

    template = LLMTemplate.get("muse_glimmer")
    quant_config = template.get_config(scheme="mxfp4", exclude_layers=EXCLUDE)
    quant_config.algo_config = [awq_cfg]

    quantizer = ModelQuantizer(quant_config)
    model = quantizer.quantize_model(model, calib_dataloader)
    model = quantizer.freeze(model)

    model.to("cpu")
    torch.cuda.empty_cache()

    dst.mkdir(parents=True, exist_ok=True)
    maybe_save_preprocessors(str(src), dst, trust_remote_code=True)

    print(f"[kutup-quant] Exporting Quark HF safetensors to {dst}...", flush=True)
    with torch.no_grad():
        export_safetensors(
            model=model,
            output_dir=str(dst),
            custom_mode="quark",
            weight_format="real_quantized",
            pack_method="reorder",
        )


def run_mxfp4_fp8attn(src: Path, dst: Path, device_str: str) -> None:
    from quark.torch import LLMTemplate, ModelQuantizer
    from quark.torch.quantization.config.config import FP8E4M3PerChannelSpec, QLayerConfig

    template = LLMTemplate(
        model_type="muse_glimmer",
        kv_layers_name=["*self_attn.k_proj", "*self_attn.v_proj"],
        q_layer_name="*self_attn.q_proj",
        exclude_layers_name=EXCLUDE,
    )
    LLMTemplate.register_template(template)

    fp8_attn_cfg = QLayerConfig(
        weight=FP8E4M3PerChannelSpec(ch_axis=0, is_dynamic=False).to_quantization_spec(),
        input_tensors=FP8E4M3PerChannelSpec(ch_axis=-1, is_dynamic=True).to_quantization_spec(),
    )

    quant_config = template.get_config(scheme="mxfp4", exclude_layers=EXCLUDE)
    quant_config.layer_quant_config = {
        "*self_attn.q_proj": fp8_attn_cfg,
        "*self_attn.k_proj": fp8_attn_cfg,
        "*self_attn.v_proj": fp8_attn_cfg,
        "*self_attn.o_proj": fp8_attn_cfg,
    }

    dst.mkdir(parents=True, exist_ok=True)
    print(f"[kutup-quant] File-to-file MXFP4-FP8Attn: {src} -> {dst}", flush=True)
    quantizer = ModelQuantizer(quant_config)
    quantizer.direct_quantize_checkpoint(
        pretrained_model_path=str(src),
        save_path=str(dst),
        device=device_str,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize Muse-Glimmer-1.5-30B with AMD Quark.")
    ap.add_argument("--src", required=True, type=Path, help="Input BF16 checkpoint directory")
    ap.add_argument("--dst", required=True, type=Path, help="Output quantized directory")
    ap.add_argument(
        "--scheme",
        choices=("awq-mxfp4", "mxfp4-fp8attn"),
        default="awq-mxfp4",
        help="Quantization scheme (default: awq-mxfp4)",
    )
    ap.add_argument("--calib-samples", type=int, default=128, help="AWQ pileval calibration samples")
    ap.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0)")
    args = ap.parse_args()

    t0 = time.time()
    if args.scheme == "awq-mxfp4":
        run_awq_mxfp4(args.src, args.dst, args.calib_samples, args.device)
    else:
        run_mxfp4_fp8attn(args.src, args.dst, args.device)

    copied = copy_aux_files(args.src, args.dst)
    elapsed = time.time() - t0
    write_manifest(args.dst, args, elapsed)
    print(
        f"[kutup-quant] Done ({args.scheme}) in {elapsed / 60:.1f} min | aux copied: {copied}",
        flush=True,
    )


if __name__ == "__main__":
    main()
