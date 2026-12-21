#!/usr/bin/env python3
"""Automated verification + benchmark gate for Kutup quantized checkpoints on vLLM/Radiance.

Checks:
  1. /health + /v1/models discovery
  2. Native MXFP4 kernel hit rate & 0 AITER fallbacks (when --container is given)
  3. Tool calling smoke check (OpenAI tool_calls)
  4. 1-stream steady-state decode (2x greedy runs, TTFT, mean spec acceptance, output hash)
  5. 8-way concurrent decode throughput
  6. ~7.3K cold prefill throughput & TTFT
"""
import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request

PROMPT_1S = (
    "Write a complete, well-commented Python implementation of a lock-free "
    "thread-safe LRU cache with TTL expiration and O(1) get/put operations, "
    "followed by unit tests using unittest."
)


def post_chat(url: str, payload: dict, timeout: int = 180) -> tuple[dict, float]:
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    return data, time.perf_counter() - t0


def stream_chat(url: str, payload: dict, timeout: int = 180) -> tuple[str, dict | None, float, float]:
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage = None
    chunks = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            item = line[6:]
            if item == "[DONE]":
                break
            obj = json.loads(item)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or ""
                )
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter() - t0
                    chunks.append(txt)
    dt = time.perf_counter() - t0
    return "".join(chunks), usage, t_first or dt, dt


def get_spec_metrics(url: str) -> dict[str, float]:
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=10) as resp:
            txt = resp.read().decode()
    except Exception:
        return {}
    out = {}
    for key in (
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    ):
        m = re.search(rf"^{re.escape(key)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", txt, re.M)
        if m:
            out[key] = float(m.group(1))
    return out


def check_container_logs(container: str) -> dict:
    info: dict = {"container": container}
    try:
        logs = subprocess.check_output(
            ["docker", "logs", container], stderr=subprocess.STDOUT, text=True
        )
    except Exception as e:
        info["error"] = str(e)
        return info
    m_lin = re.search(r"linear layers:\s+(\d+)/(\d+) on our kernel,\s+(\d+) FORCED ONTO AITER", logs)
    if m_lin:
        info["mxfp4_native_layers"] = f"{m_lin.group(1)}/{m_lin.group(2)}"
        info["aiter_fallbacks"] = int(m_lin.group(3))
    m_kv = re.search(r"GPU KV cache size:\s+([\d,]+) tokens", logs)
    if m_kv:
        info["kv_cache_tokens"] = int(m_kv.group(1).replace(",", ""))
    info["int2_draft_head"] = "INT2_DRAFT_HEAD (lazy):" in logs
    info["verify_head"] = "VERIFY_HEAD:" in logs
    info["silu_mul_quant"] = "standalone silu_mul_quant installed" in logs
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & benchmark a running vLLM/Radiance server.")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="", help="Served model name (auto-detected if omitted)")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--container", default="", help="Optional docker container name for log checks")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON benchmark report")
    args = ap.parse_args()

    url = args.url.rstrip("/")
    with urllib.request.urlopen(f"{url}/v1/models", timeout=15) as r:
        models = json.loads(r.read().decode())["data"]
    assert models, "No models returned by /v1/models"
    model = args.model or models[0]["id"]
    max_len = models[0].get("max_model_len")

    extra = {"chat_template_kwargs": {"reasoning_effort": args.reasoning_effort}} if args.reasoning_effort else {}

    # 1. Warmup
    stream_chat(url, {
        "model": model,
        "messages": [{"role": "user", "content": "Say hi in 3 words."}],
        "max_tokens": 64,
        "temperature": 0,
        **extra,
    })

    # 2. Tool calling check
    tool_resp, _ = post_chat(url, {
        "model": model,
        "messages": [{"role": "user", "content": "Check the weather in Istanbul using the get_weather tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
        "tool_choice": "auto",
        "max_tokens": 256,
        "temperature": 0,
        **extra,
    })
    tcs = tool_resp["choices"][0]["message"].get("tool_calls") or []
    tool_pass = any(tc.get("function", {}).get("name") == "get_weather" for tc in tcs)

    # 3. 1-stream decode (2x steady-state)
    m0 = get_spec_metrics(url)
    runs_1s = []
    out_hash = ""
    for _ in range(2):
        txt, usage, ttft, dt = stream_chat(url, {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT_1S}],
            "max_tokens": 512,
            "temperature": 0,
            **extra,
        })
        ctok = (usage or {}).get("completion_tokens", 0)
        dec_t = max(dt - ttft, 1e-6)
        tok_s = (ctok - 1) / dec_t if ctok > 1 else ctok / dt
        runs_1s.append((round(tok_s, 1), ctok, round(ttft, 3)))
        out_hash = hashlib.sha256(txt.encode()).hexdigest()[:12]
    m1 = get_spec_metrics(url)
    drafts = m1.get("vllm:spec_decode_num_drafts_total", 0) - m0.get("vllm:spec_decode_num_drafts_total", 0)
    acc = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    mean_acc = round(acc / drafts, 2) if drafts > 0 else 0.0

    # 4. 8-way concurrent decode
    t0 = time.perf_counter()
    def one_c(i: int) -> int:
        data, _ = post_chat(url, {
            "model": model,
            "messages": [{"role": "user", "content": f"Topic #{i}: Explain how virtual memory page tables work in Linux with concrete examples."}],
            "max_tokens": 256,
            "temperature": 0,
            **extra,
        })
        return data["usage"]["completion_tokens"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        ctoks = list(ex.map(one_c, range(8)))
    dt8 = time.perf_counter() - t0
    agg8 = round(sum(ctoks) / dt8, 1)

    # 5. Cold prefill (~7.3K tokens)
    nonce = f"bench-{time.time_ns()}"
    para = "The quick brown fox jumps over the lazy dog while distributed consensus protocols ensure fault tolerance across replicated state machines. "
    big_prompt = f"[{nonce}] Summarize the main theme of this text in one sentence:\n" + (para * 340)
    _, usage_p, ttft_p, _ = stream_chat(url, {
        "model": model,
        "messages": [{"role": "user", "content": big_prompt}],
        "max_tokens": 32,
        "temperature": 0,
        **extra,
    })
    ptok = (usage_p or {}).get("prompt_tokens", 0)
    prefill_tps = round(ptok / max(ttft_p, 1e-6), 1)

    best_1s = max(runs_1s, key=lambda x: x[0])
    report = {
        "model": model,
        "max_model_len": max_len,
        "tool_call_pass": tool_pass,
        "decode_1s_tok_s": best_1s[0],
        "decode_1s_runs": [r[0] for r in runs_1s],
        "short_ttft_s": best_1s[2],
        "mean_spec_accept": mean_acc,
        "greedy_hash": out_hash,
        "concurrent_8x_tok_s": agg8,
        "concurrent_8x_per_stream": round(agg8 / 8.0, 1),
        "cold_prefill_tokens": ptok,
        "cold_prefill_tok_s": prefill_tps,
        "cold_prefill_ttft_s": round(ttft_p, 2),
    }
    if args.container:
        report["runtime"] = check_container_logs(args.container)

    print(json.dumps(report, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")

    if not tool_pass:
        print("[verify_bench] WARNING: tool_call_pass=False", file=sys.stderr)
    if args.container and report["runtime"].get("aiter_fallbacks", 0) > 0:
        print("[verify_bench] FAIL: non-zero AITER fallbacks!", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
