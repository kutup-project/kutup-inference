#!/usr/bin/env python3
"""Calibrate exact per-layer FP8 KV cache scales (k_scale, v_scale) for Qwen4-35B-A3B QSA layers.

Runs a short real forward pass on diverse agentic/code/reasoning/long-context prompts (TP=2)
with a lightweight hook on `ops.reshape_and_cache_flash` to capture per-layer K and V
activation maxima and 99.999th percentiles across both TP ranks, then computes optimal
FP8 E4M3 scales = max(p99.999 * 1.10, max_abs * 1.02) / 448.0.
"""
import argparse
import glob
import json
import os
import tempfile

import torch

FP8_MAX = 448.0


def build_calibration_prompts(repo_root: str) -> list[str]:
    prompts = [
        # Agentic tool-calling JSON & debugging
        (
            "You are a senior systems engineer debugging a distributed ROCm inference engine. "
            "Read the tool output below and produce a JSON tool call with exact line numbers and root cause.\n"
            + json.dumps({
                "tool": "run_command",
                "status": "failed",
                "exit_code": 134,
                "stderr": "HSA_STATUS_ERROR_MEMORY_FAULT at 0x7fef3cd28000 in gdn_conv_prep_w4_h128_bf16",
                "metrics": {"ttft_s": 3.87, "decode_ms": 15.32, "al": 3.50, "cache_hit": 0.951},
            }, indent=2) * 8
        ),
        # Mathematical / algorithmic reasoning
        (
            "Prove that for any n x n symmetric positive definite matrix A, the Cholesky factorization "
            "A = L L^T exists and is unique, and derive the numerical stability bound for solving "
            "(I + strict_lower(diag(beta) K K^T exp(dg)))^-1 in chunked GatedDeltaNet recurrence with "
            "FP32 accumulators and BF16 inputs. Show every intermediate inequality carefully.\n"
        ) * 6,
        # Multilingual + structured markdown
        (
            "Summarize the architectural trade-offs between sparse indexed attention (QSA), "
            "GatedDeltaNet linear attention, and HyperConnections (HC=4) for 256K-context agentic "
            "coding workloads on RDNA4 (gfx1201). Include Turkish, English, and Python pseudocode.\n"
            "Türkçe özet: Uzun bağlamlı ajan iş yüklerinde önbellek isabet oranı %95 üzerinde olduğunda "
            "hem soğuk ön-doldurma hem de kod çözme gecikmesi kritik hale gelir.\n"
        ) * 6,
    ]

    # Real HIP / Python source code chunks from this repo (realistic agentic coding context!)
    code_files = [
        os.path.join(repo_root, "radiance_qsa.hip"),
        os.path.join(repo_root, "radiance_qwen4_hc.hip"),
        os.path.join(repo_root, "radiance_mxfp4_moe.hip"),
        os.path.join(repo_root, "qwen4/files/radiance_gdn.py"),
    ]
    for cf in code_files:
        if os.path.isfile(cf):
            with open(cf, errors="ignore") as f:
                txt = f.read()
            # Slice into ~6000-char (~1800-token) chunks
            for start in range(0, min(len(txt), 24000), 6000):
                chunk = txt[start : start + 6000]
                if len(chunk) > 500:
                    prompts.append(f"Review this file ({os.path.basename(cf)}):\n```\n{chunk}\n```\nFind any bugs:")
    return prompts[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/Qwen4-35B-A3B-Quark-MXFP4")
    ap.add_argument("--repo", default="/patches")
    ap.add_argument("--out", default="/tmp/qsa_kv_scales.json")
    ap.add_argument("--tp", type=int, default=2)
    args = ap.parse_args()

    # Load layer_types from config to map QSA call order -> exact layer_idx
    with open(os.path.join(args.model, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    qsa_layer_ids = [i for i, t in enumerate(tc["layer_types"]) if t == "full_attention"]
    print(f"[cal] QSA layer IDs ({len(qsa_layer_ids)}): {qsa_layer_ids}", flush=True)

    stats_dir = tempfile.mkdtemp(prefix="qsa_cal_")
    os.environ["QSA_CAL_STATS_DIR"] = stats_dir
    os.environ["QSA_CAL_NUM_LAYERS"] = str(len(qsa_layer_ids))

    # Install a sitecustomize-free worker hook by patching reshape_and_cache_flash inside
    # a tiny worker_extension_cls!
    prompts = build_calibration_prompts(args.repo)
    print(f"[cal] Built {len(prompts)} calibration prompts (~{sum(len(p) for p in prompts)//4} est tokens)", flush=True)

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
        max_model_len=8192,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        kv_cache_dtype="auto",
        enforce_eager=True,
        worker_extension_cls="calibrate_qsa_kv_ext.QSACalWorkerExt",
    )

    # Enable recording AFTER warmup (so dummy warmup garbage doesn't pollute scales!)
    llm.collective_rpc("start_cal")
    sp = SamplingParams(max_tokens=16, temperature=0.0)
    llm.generate(prompts, sp)
    per_rank = llm.collective_rpc("finish_cal")

    # Aggregate max across all TP ranks per QSA layer
    merged = {}
    for rank_idx, rdata in enumerate(per_rank):
        for slot_str, st in rdata.items():
            slot = int(slot_str)
            lid = qsa_layer_ids[slot]
            cur = merged.setdefault(lid, {"k_max": 0.0, "v_max": 0.0, "k_p9999": 0.0, "v_p9999": 0.0, "calls": 0})
            cur["k_max"] = max(cur["k_max"], st["k_max"])
            cur["v_max"] = max(cur["v_max"], st["v_max"])
            cur["k_p9999"] = max(cur["k_p9999"], st["k_p9999"])
            cur["v_p9999"] = max(cur["v_p9999"], st["v_p9999"])
            cur["calls"] = max(cur["calls"], st["calls"])

    out_scales = {}
    print("\n=== Calibrated QSA FP8 KV Scales ===")
    for lid in qsa_layer_ids:
        st = merged[lid]
        # Safe upper bound: max(p99.99 * 1.15, k_max * 1.02) / 448.0 so outliers never clip catastrophically
        k_bound = max(st["k_p9999"] * 1.15, st["k_max"] * 1.02)
        v_bound = max(st["v_p9999"] * 1.15, st["v_max"] * 1.02)
        k_scale = float(max(k_bound / FP8_MAX, 1e-6))
        v_scale = float(max(v_bound / FP8_MAX, 1e-6))
        out_scales[str(lid)] = {
            "k_scale": k_scale,
            "v_scale": v_scale,
            "k_max": st["k_max"],
            "v_max": st["v_max"],
            "k_p9999": st["k_p9999"],
            "v_p9999": st["v_p9999"],
            "calls": st["calls"],
        }
        print(
            f"  layer {lid:2d}: k_max={st['k_max']:7.3f} (p99.99={st['k_p9999']:6.3f}) -> k_scale={k_scale:.6f} | "
            f"v_max={st['v_max']:7.3f} (p99.99={st['v_p9999']:6.3f}) -> v_scale={v_scale:.6f} (calls={st['calls']})"
        )

    with open(args.out, "w") as f:
        json.dump(out_scales, f, indent=2)
    print(f"\nSaved calibrated scales -> {args.out}")


if __name__ == "__main__":
    main()
