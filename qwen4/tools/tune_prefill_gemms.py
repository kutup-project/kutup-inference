#!/usr/bin/env python3
"""Generate read-only pre-tuned PyTorch TunableOp CSV for Qwen4-35B-A3B prefill GEMMs on gfx1201.

Tunes ONLY prefill shapes (M >= 560; ZERO decode M <= 64 shapes so DFlash2 AL is untouched):
  - BF16 projections: HC w_down (260/256x8192), QSA idx_qk (640x2048), MoE router (256x2048),
    ShExp gate (1x2048), GDN ba (32x2048), and fallback BF16 attention linears
  - FP8 row-wise _scaled_mm projections: GDN in_proj_qkvz (6144x2048), GDN/QSA out (2048x2048),
    QSA qkv_proj (4608x2048)

Outputs a clean CSV that can be loaded with PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0
for zero startup/runtime tuning overhead.
"""
import argparse
import os
import torch
import torch.cuda.tunable as tunable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out/tunableop_gfx1201_qwen4.csv")
    ap.add_argument("--max-ms", type=int, default=2000)
    args = ap.parse_args()

    torch.cuda.set_device(0)
    tunable.set_filename(args.out, insert_device_ordinal=False)
    tunable.enable(True)
    tunable.tuning_enable(True)
    tunable.set_max_tuning_duration(args.max_ms)

    # Exact Qwen4 prefill chunk sizes (block_size=2240, quarters, doubles)
    m_list = [560, 1120, 1680, 2240, 4480]

    bf16_shapes = [
        (260, 8192),   # HC w_down + inject (80x)
        (256, 8192),   # HC final w_down (1x)
        (8192, 256),   # HC final w_up (1x)
        (640, 2048),   # QSA indexer qk (10x)
        (256, 2048),   # MoE router (40x)
        (1, 2048),     # ShExp gate (40x)
        (32, 2048),    # GDN in_proj_ba (30x)
        (6176, 2048),  # BF16 fallback GDN merged in_proj (30x)
        (2048, 2048),  # BF16 fallback GDN/QSA out_proj (40x)
        (4608, 2048),  # BF16 fallback QSA qkv_proj (10x)
    ]

    fp8_shapes = [
        (6144, 2048),  # FP8 GDN in_proj_qkvz (30x)
        (2048, 2048),  # FP8 GDN/QSA out_proj (40x)
        (4608, 2048),  # FP8 QSA qkv_proj (10x)
    ]

    print(f"[tune] Tuning {len(bf16_shapes)} BF16 + {len(fp8_shapes)} FP8 shapes across {len(m_list)} M values...", flush=True)
    for M in m_list:
        for N, K in bf16_shapes:
            x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
            w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
            torch.nn.functional.linear(x, w)
        for N, K in fp8_shapes:
            xa = torch.randn(M, K, device="cuda").to(torch.float8_e4m3fn)
            wb = torch.randn(N, K, device="cuda").to(torch.float8_e4m3fn).t()
            sa = torch.ones(M, 1, dtype=torch.float32, device="cuda")
            sb = torch.ones(1, N, dtype=torch.float32, device="cuda")
            torch._scaled_mm(xa, wb, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        print(f"  done M={M}", flush=True)

    # PyTorch TunableOp auto-writes to args.out on tune; verify file exists
    results = tunable.get_results()
    print(f"[tune] Total tuned entries: {len(results)}")
    # Write clean CSV manually if PyTorch hasn't flushed yet
    if not os.path.isfile(args.out) or os.path.getsize(args.out) == 0:
        with open(args.out, "w") as f:
            f.write("Validator,PT_VERSION,2.10\n")
            for op, sig, sol, t in results:
                f.write(f"{op},{sig},{sol},{t}\n")
    print(f"[tune] Wrote {args.out} ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
