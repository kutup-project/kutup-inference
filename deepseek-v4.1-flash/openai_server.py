#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping kutup-strata's strata-ds41 (--serve-stdio).

Supports /health, /v1/models, /v1/chat/completions (streaming & non-streaming,
<think>...</think> reasoning split), and /v1/completions.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import jinja2
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

sys.path.insert(0, "/home/aa/_e/development/kutup-project/kutup-strata/tools/ds41_convert")
from tokenizer import Tokenizer as Ds41Tokenizer


class Ds41Backend:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.model_id = args.served_model_name
        self.lock = asyncio.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.ready_info: Dict[str, Any] = {}
        self.tokenizer: Optional[Ds41Tokenizer] = None
        self.chat_template: Optional[jinja2.Template] = None
        self.eos_ids: List[int] = []

    def prepare_tokenizer(self) -> None:
        tok_dir = Path(self.args.tokenizer_dir)
        tok_dir.mkdir(parents=True, exist_ok=True)
        vocab_path = tok_dir / "vocab.json"
        merges_path = tok_dir / "merges.txt"
        tok_json = tok_dir / "tokenizer.json"
        tt_path = tok_dir / "token_type.json"
        if not vocab_path.exists() or not merges_path.exists():
            cmd = [
                self.args.binary,
                "--model", self.args.model,
                "--extract-tokenizer", str(tok_dir),
            ]
            subprocess.run(cmd, check=True)

        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        tokens = [""] * len(vocab)
        for k, v in vocab.items():
            tokens[v] = k
        merges = [ln for ln in merges_path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
        token_types = json.loads(tt_path.read_text(encoding="utf-8")) if tt_path.exists() else None
        meta = json.loads(tok_json.read_text(encoding="utf-8")) if tok_json.exists() else {}
        self.tokenizer = Ds41Tokenizer(tokens, merges, token_types=token_types, pre=meta.get("pre", "joyai-llm"))

        eos = meta.get("special_ids", {}).get("tokenizer.ggml.eos_token_id")
        if eos is not None:
            self.eos_ids.append(int(eos))
        for tok_s in ("<｜end▁of▁sentence｜>", "<|end_of_sentence|>", "<|eot_id|>", "</s>"):
            tid = vocab.get(tok_s)
            if tid is not None and int(tid) not in self.eos_ids:
                self.eos_ids.append(int(tid))

        tpl_path = tok_dir / "chat_template.jinja"
        if tpl_path.exists():
            env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
            self.chat_template = env.from_string(tpl_path.read_text(encoding="utf-8"))

    def start(self) -> None:
        self.prepare_tokenizer()
        env = os.environ.copy()
        env["HIP_VISIBLE_DEVICES"] = self.args.gpus
        cmd = [
            self.args.binary,
            "--model", self.args.model,
            "--gpus", ",".join(str(i) for i in range(len(self.args.gpus.split(",")))),
            "--max-context", str(self.args.max_context),
            "--kv", self.args.kv,
            "--vram-reserve-mib", str(self.args.vram_reserve_mib),
            "--serve-stdio",
        ]
        if self.args.threads > 0:
            cmd += ["--threads", str(self.args.threads)]
        if self.args.profile and Path(self.args.profile).exists():
            cmd += ["--profile", self.args.profile]
        if self.args.user_profile:
            cmd += ["--user-profile", self.args.user_profile]
        if self.args.dspark:
            cmd += ["--dspark", "--dspark-experts", str(self.args.dspark_experts), "--dspark-drafts", str(self.args.dspark_drafts)]
            if self.args.dspark_profile and Path(self.args.dspark_profile).exists():
                cmd += ["--dspark-profile", self.args.dspark_profile]

        print(f"[ds41-server] Launching: {' '.join(cmd)}", file=sys.stderr, flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("strata-ds41 exited before ready")
        msg = json.loads(line)
        if msg.get("type") != "ready":
            raise RuntimeError(f"Unexpected startup message: {msg}")
        self.ready_info = msg
        print(f"[ds41-server] Engine ready: {msg}", file=sys.stderr, flush=True)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def render_chat(self, messages: List[Dict[str, Any]], add_generation_prompt: bool = True) -> str:
        if self.chat_template is not None:
            try:
                return self.chat_template.render(
                    messages=messages,
                    add_generation_prompt=add_generation_prompt,
                    bos_token="<｜begin▁of▁sentence｜>",
                    eos_token="<｜end▁of▁sentence｜>",
                )
            except Exception as e:
                print(f"[ds41-server] chat_template render fallback: {e}", file=sys.stderr)
        parts = ["<｜begin▁of▁sentence｜>"]
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
            if role == "system":
                parts.append(f"{content}\n\n")
            elif role == "user":
                parts.append(f"<｜User｜>{content}")
            elif role == "assistant":
                parts.append(f"<｜Assistant｜>{content}<｜end▁of▁sentence｜>")
        if add_generation_prompt:
            parts.append("<｜Assistant｜>")
        return "".join(parts)

    def encode(self, text: str) -> List[int]:
        assert self.tokenizer is not None
        return self.tokenizer.encode(text, parse_special=True)

    def decode(self, ids: List[int]) -> str:
        assert self.tokenizer is not None
        return self.tokenizer.decode(ids)

    async def generate(
        self,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        stop_tokens: List[int],
    ) -> AsyncGenerator[Dict[str, Any], None]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        req = {
            "prompt_tokens": prompt_tokens,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "stop_tokens": stop_tokens,
        }
        loop = asyncio.get_running_loop()
        async with self.lock:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            finished = False
            try:
                while True:
                    line = await loop.run_in_executor(None, self.proc.stdout.readline)
                    if not line:
                        finished = True
                        raise RuntimeError("strata-ds41 process terminated unexpectedly")
                    ev = json.loads(line)
                    if ev.get("type") in ("done", "error"):
                        finished = True
                    yield ev
                    if finished:
                        break
            finally:
                # If client disconnected mid-stream (CancelledError), synchronously drain stdout until done/error
                # so the persistent stdio pipe can never desync across requests.
                while not finished and self.proc and self.proc.poll() is None:
                    line = self.proc.stdout.readline()
                    if not line:
                        break
                    try:
                        ev = json.loads(line)
                        if ev.get("type") in ("done", "error"):
                            finished = True
                    except Exception:
                        break


def build_app(backend: Ds41Backend) -> FastAPI:
    app = FastAPI(title="kutup-strata DeepSeek-V4.1 OpenAI Server")

    @app.get("/health")
    async def health():
        ok = backend.proc is not None and backend.proc.poll() is None
        return JSONResponse({"status": "ok" if ok else "dead", "engine": backend.ready_info}, status_code=200 if ok else 503)

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{
                "id": backend.model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "kutup-strata",
                "max_model_len": backend.args.max_context,
            }],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages", [])
        if not messages:
            raise HTTPException(400, "messages is required")
        prompt_text = backend.render_chat(messages, add_generation_prompt=True)
        prompt_tokens = backend.encode(prompt_text)
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 2048)
        temperature = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 40))
        stream = bool(body.get("stream", False))
        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            gen_ids: List[int] = []
            finish_reason = "length"
            usage = {"prompt_tokens": len(prompt_tokens), "completion_tokens": 0, "total_tokens": len(prompt_tokens)}
            async for ev in backend.generate(prompt_tokens, max_tokens, temperature, top_p, top_k, backend.eos_ids):
                if ev["type"] == "token":
                    gen_ids.append(ev["id"])
                elif ev["type"] == "done":
                    finish_reason = ev.get("finish_reason", "stop")
                    usage["completion_tokens"] = ev.get("completion_tokens", len(gen_ids))
                    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
                elif ev["type"] == "error":
                    raise HTTPException(500, ev.get("message", "engine error"))
            text = backend.decode(gen_ids)
            reasoning = None
            content = text
            if "</think>" in text:
                r_part, c_part = text.split("</think>", 1)
                reasoning = r_part.replace("<think>", "").strip()
                content = c_part.lstrip()
            msg_out: Dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning is not None:
                msg_out["reasoning_content"] = reasoning
            return {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": backend.model_id,
                "choices": [{"index": 0, "message": msg_out, "finish_reason": finish_reason}],
                "usage": usage,
            }

        starts_in_think = prompt_text.rstrip().endswith("<think>")

        async def sse_gen():
            gen_ids: List[int] = []
            prev_text = ""
            in_think = starts_in_think
            emitted_think_len = 0
            emitted_content_len = 0
            finish_reason = "stop"
            async for ev in backend.generate(prompt_tokens, max_tokens, temperature, top_p, top_k, backend.eos_ids):
                if ev["type"] == "token":
                    gen_ids.append(ev["id"])
                    full = backend.decode(gen_ids)
                    delta: Dict[str, Any] = {}
                    if "</think>" in full:
                        r_part, c_part = full.split("</think>", 1)
                        r_clean = r_part.replace("<think>", "")
                        if len(r_clean) > emitted_think_len:
                            delta["reasoning_content"] = r_clean[emitted_think_len:]
                            emitted_think_len = len(r_clean)
                        c_clean = c_part.lstrip("\n")
                        if len(c_clean) > emitted_content_len:
                            delta["content"] = c_clean[emitted_content_len:]
                            emitted_content_len = len(c_clean)
                        in_think = False
                    elif in_think or full.startswith("<think>"):
                        in_think = True
                        r_clean = full.replace("<think>", "")
                        if len(r_clean) > emitted_think_len:
                            delta["reasoning_content"] = r_clean[emitted_think_len:]
                            emitted_think_len = len(r_clean)
                    else:
                        if len(full) > len(prev_text):
                            delta["content"] = full[len(prev_text):]
                    prev_text = full
                    if delta:
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": backend.model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                elif ev["type"] == "done":
                    finish_reason = ev.get("finish_reason", "stop")
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": backend.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                elif ev["type"] == "error":
                    yield f"data: {json.dumps({'error': ev.get('message', 'engine error')})}\n\n"
                    yield "data: [DONE]\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        """Anthropic Messages API (/v1/messages) with streaming & thinking block support."""
        body = await request.json()
        raw_messages = body.get("messages", [])
        if not raw_messages:
            raise HTTPException(400, "messages is required")

        messages: List[Dict[str, Any]] = []
        system = body.get("system")
        if system:
            if isinstance(system, list):
                sys_text = "\n".join(b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text")
            else:
                sys_text = str(system)
            if sys_text:
                messages.append({"role": "system", "content": sys_text})
        for m in raw_messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
            messages.append({"role": role, "content": str(content)})

        prompt_text = backend.render_chat(messages, add_generation_prompt=True)
        prompt_tokens = backend.encode(prompt_text)
        max_tokens = int(body.get("max_tokens") or 2048)
        temperature = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 40))
        stream = bool(body.get("stream", False))
        mid = f"msg_{uuid.uuid4().hex[:20]}"
        model_name = body.get("model") or backend.model_id

        if not stream:
            gen_ids: List[int] = []
            stop_reason = "max_tokens"
            async for ev in backend.generate(prompt_tokens, max_tokens, temperature, top_p, top_k, backend.eos_ids):
                if ev["type"] == "token":
                    gen_ids.append(ev["id"])
                elif ev["type"] == "done":
                    stop_reason = "end_turn" if ev.get("finish_reason") == "stop" else "max_tokens"
                elif ev["type"] == "error":
                    raise HTTPException(500, ev.get("message", "engine error"))
            text = backend.decode(gen_ids)
            blocks: List[Dict[str, Any]] = []
            if "</think>" in text:
                r_part, c_part = text.split("</think>", 1)
                r_clean = r_part.replace("<think>", "").strip()
                if r_clean:
                    blocks.append({"type": "thinking", "thinking": r_clean})
                blocks.append({"type": "text", "text": c_part.lstrip()})
            else:
                blocks.append({"type": "text", "text": text})
            return {
                "id": mid,
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": len(prompt_tokens), "output_tokens": len(gen_ids)},
            }

        starts_in_think = prompt_text.rstrip().endswith("<think>")

        async def anthropic_sse():
            def emit(event: str, data: Dict[str, Any]) -> str:
                return f"event: {event}\ndata: {json.dumps(data)}\n\n"

            yield emit("message_start", {
                "type": "message_start",
                "message": {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": len(prompt_tokens), "output_tokens": 0},
                },
            })

            gen_ids: List[int] = []
            block_idx = -1
            cur_block_type: Optional[str] = None
            emitted_think_len = 0
            emitted_text_len = 0
            stop_reason = "end_turn"

            async for ev in backend.generate(prompt_tokens, max_tokens, temperature, top_p, top_k, backend.eos_ids):
                if ev["type"] == "token":
                    gen_ids.append(ev["id"])
                    full = backend.decode(gen_ids)
                    if "</think>" in full:
                        r_part, c_part = full.split("</think>", 1)
                        r_clean = r_part.replace("<think>", "")
                        if len(r_clean) > emitted_think_len:
                            if cur_block_type != "thinking":
                                if cur_block_type is not None:
                                    yield emit("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                                block_idx += 1
                                cur_block_type = "thinking"
                                yield emit("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}})
                            yield emit("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": r_clean[emitted_think_len:]}})
                            emitted_think_len = len(r_clean)
                        c_clean = c_part.lstrip("\n")
                        if len(c_clean) > emitted_text_len:
                            if cur_block_type != "text":
                                if cur_block_type is not None:
                                    yield emit("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                                block_idx += 1
                                cur_block_type = "text"
                                yield emit("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}})
                            yield emit("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": c_clean[emitted_text_len:]}})
                            emitted_text_len = len(c_clean)
                    elif starts_in_think or full.startswith("<think>"):
                        r_clean = full.replace("<think>", "")
                        if len(r_clean) > emitted_think_len:
                            if cur_block_type != "thinking":
                                block_idx += 1
                                cur_block_type = "thinking"
                                yield emit("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}})
                            yield emit("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": r_clean[emitted_think_len:]}})
                            emitted_think_len = len(r_clean)
                    else:
                        if len(full) > emitted_text_len:
                            if cur_block_type != "text":
                                block_idx += 1
                                cur_block_type = "text"
                                yield emit("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}})
                            yield emit("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": full[emitted_text_len:]}})
                            emitted_text_len = len(full)
                elif ev["type"] == "done":
                    stop_reason = "end_turn" if ev.get("finish_reason") == "stop" else "max_tokens"
                    if cur_block_type is not None:
                        yield emit("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                    yield emit("message_delta", {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                        "usage": {"output_tokens": ev.get("completion_tokens", len(gen_ids))},
                    })
                    yield emit("message_stop", {"type": "message_stop"})
                elif ev["type"] == "error":
                    yield emit("error", {"type": "error", "error": {"type": "api_error", "message": ev.get("message", "engine error")}})

        return StreamingResponse(anthropic_sse(), media_type="text/event-stream")

    return app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--binary", default="/home/aa/_e/development/kutup-project/kutup-strata/build-hip/src/deepseek41/strata-ds41")
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer-dir", default="/home/aa/_e/inference/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-Basalt/tokenizer")
    p.add_argument("--profile", default="/home/aa/_e/development/kutup-project/kutup-strata/data/profiles/deepseek41-40x384.prof")
    p.add_argument("--user-profile", default="")
    p.add_argument("--served-model-name", default="DeepSeek-V4.1-Flash-1214-UD-IQ1_M")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--max-context", type=int, default=1048576)
    p.add_argument("--kv", default="fp8")
    p.add_argument("--vram-reserve-mib", type=int, default=2048)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--dspark", action="store_true")
    p.add_argument("--dspark-profile", default="/home/aa/_e/development/kutup-project/kutup-strata/data/profiles/deepseek41-dspark-3x128.prof")
    p.add_argument("--dspark-experts", type=int, default=64)
    p.add_argument("--dspark-drafts", type=int, default=5)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    backend = Ds41Backend(args)
    backend.start()
    try:
        app = build_app(backend)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        backend.stop()


if __name__ == "__main__":
    main()
