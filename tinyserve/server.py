"""OpenAI-compatible HTTP server with SSE streaming.

    python -m tinyserve.server --model-dir ~/models/Qwen3-0.6B --port 8000
    curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
         -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'

Threading model, the part interviewers ask about:
  * The engine (and the GPU) belong to ONE background thread that loops
    `engine.step()`. PyTorch and our scheduler are not thread-safe, and one
    owner means no locks on the hot path.
  * HTTP handlers run on the asyncio event loop. They never touch the engine:
    they put new Sequences on a thread-safe inbox queue and then await their
    own asyncio.Queue of tokens.
  * After each step the engine thread hands tokens back with
    loop.call_soon_threadsafe(queue.put_nowait, ...), the only safe way to
    wake an asyncio coroutine from another thread.
"""

# No `from __future__ import annotations` here: FastAPI must resolve the request
# models defined inside create_app() at runtime, and string annotations would hide them.

import argparse
import asyncio
import json
import queue
import threading
import time
import uuid
from collections.abc import AsyncIterator
from typing import Protocol

from tinyserve.engine import LLMEngine
from tinyserve.sequence import SamplingParams, Sequence


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


class HFTokenizer:
    """Adapter over the `tokenizers` library (tokenizer.json from the checkpoint)."""

    def __init__(self, path: str):
        from tokenizers import Tokenizer as _T

        self._tok = _T.from_file(path)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)


def chat_template(messages: list[dict]) -> str:
    """Qwen's ChatML format. The empty <think> block switches Qwen3's
    reasoning mode off, so answers start immediately."""
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    return "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class AsyncEngine:
    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self._inbox: queue.Queue = queue.Queue()
        self._streams: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            # Block when idle instead of spinning; wake as soon as a request arrives.
            try:
                item = self._inbox.get(timeout=0.05 if not self.engine.has_work() else 0)
                while True:
                    seq, err_cb = item
                    try:
                        self.engine.add_request(seq)
                    except ValueError as e:
                        err_cb(e)
                    item = self._inbox.get_nowait()
            except queue.Empty:
                pass
            if not self.engine.has_work():
                continue
            for out in self.engine.step():
                if out.new_token is None:
                    continue
                stream = self._streams.get(out.seq.seq_id)
                if stream is None:
                    # Client disconnected. The sequence still runs to completion;
                    # aborting it early is listed under future work.
                    continue
                loop, q = stream
                loop.call_soon_threadsafe(q.put_nowait, (out.new_token, out.finished))

    async def stream(self, prompt_ids: list[int], params: SamplingParams) -> AsyncIterator[int]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        seq = Sequence(prompt_ids, params)
        self._streams[seq.seq_id] = (loop, q)

        def on_error(e: Exception) -> None:
            loop.call_soon_threadsafe(q.put_nowait, e)

        self._inbox.put((seq, on_error))
        try:
            while True:
                item = await q.get()
                if isinstance(item, Exception):
                    raise item
                tok, finished = item
                yield tok
                if finished:
                    return
        finally:
            self._streams.pop(seq.seq_id, None)

    def shutdown(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def create_app(engine: AsyncEngine, tokenizer: Tokenizer, model_name: str = "tinyserve"):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    class CompletionRequest(BaseModel):
        prompt: str
        max_tokens: int = 128
        temperature: float = 0.0
        stream: bool = False

    class ChatRequest(BaseModel):
        messages: list[dict]
        max_tokens: int = 128
        temperature: float = 0.0
        stream: bool = False

    app = FastAPI(title="TinyServe")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    async def run(prompt: str, req, chat: bool):
        ids = tokenizer.encode(prompt)
        if not ids:
            raise HTTPException(400, "empty prompt")
        params = SamplingParams(max_new_tokens=req.max_tokens, temperature=req.temperature)
        rid = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:24]}"
        obj = "chat.completion" if chat else "text_completion"
        created = int(time.time())

        def chunk(text: str, finish: str | None) -> dict:
            if chat:
                choice = {"index": 0, "delta": {"content": text}, "finish_reason": finish}
            else:
                choice = {"index": 0, "text": text, "finish_reason": finish}
            return {"id": rid, "object": obj + ".chunk" * chat, "created": created,
                    "model": model_name, "choices": [choice]}  # fmt: skip

        async def events() -> AsyncIterator[tuple[str, str | None]]:
            """Yields (new_text, finish_reason). Re-decodes the whole output each
            time and sends the difference: decoding token by token would break
            multi-byte UTF-8 characters split across tokens."""
            out: list[int] = []
            sent = ""
            n = 0
            async for tok in engine.stream(ids, params):
                out.append(tok)
                n += 1
                text = tokenizer.decode(out)
                if text.endswith("\ufffd"):  # incomplete UTF-8 sequence, wait for more
                    continue
                if len(text) > len(sent):
                    yield text[len(sent) :], None
                    sent = text
            yield "", "length" if n >= req.max_tokens else "stop"

        if req.stream:

            async def sse():
                async for text, finish in events():
                    yield f"data: {json.dumps(chunk(text, finish))}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        text, finish = "", None
        try:
            async for piece, fin in events():
                text += piece
                finish = fin or finish
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        choice = {"index": 0, "finish_reason": finish}
        if chat:
            choice["message"] = {"role": "assistant", "content": text}
        else:
            choice["text"] = text
        return {"id": rid, "object": obj, "created": created, "model": model_name,
                "choices": [choice]}  # fmt: skip

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        return await run(req.prompt, req, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest):
        return await run(chat_template(req.messages), req, chat=True)

    return app


def main() -> None:
    import torch
    import uvicorn

    from tinyserve.engine import EngineConfig
    from tinyserve.scheduler import SchedulerConfig
    from tinyserve.weights import load_model

    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--kv-cache-gb", type=float, default=1.5)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--max-num-batched-tokens", type=int, default=512)
    p.add_argument("--preemption", choices=["recompute", "swap", "none"], default="recompute")
    p.add_argument("--triton", action="store_true")
    a = p.parse_args()

    model = load_model(a.model_dir, device="cuda", dtype=torch.bfloat16)
    cfg = EngineConfig(
        block_size=a.block_size,
        kv_cache_bytes=int(a.kv_cache_gb * 2**30),
        num_cpu_blocks=512 if a.preemption == "swap" else 0,
        use_triton=a.triton,
        scheduler=SchedulerConfig(
            max_num_batched_tokens=a.max_num_batched_tokens,
            chunked_prefill=True,
            preemption=a.preemption,
        ),
    )
    engine = AsyncEngine(LLMEngine(model, cfg))
    tok = HFTokenizer(f"{a.model_dir}/tokenizer.json")
    uvicorn.run(create_app(engine, tok, model_name=a.model_dir.rstrip("/").split("/")[-1]),
                host=a.host, port=a.port)  # fmt: skip


if __name__ == "__main__":
    main()
