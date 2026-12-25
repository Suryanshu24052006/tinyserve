"""Milestone 7: the HTTP API, on the tiny model with a toy tokenizer."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tinyserve import greedy_generate, load_model  # noqa: E402
from tinyserve.engine import EngineConfig, LLMEngine  # noqa: E402
from tinyserve.scheduler import SchedulerConfig  # noqa: E402
from tinyserve.server import AsyncEngine, create_app  # noqa: E402


class ByteTokenizer:
    """One token per byte (ids 10..137 for ASCII), so tests need no tokenizer file."""

    def encode(self, text):
        return [10 + (b % 128) for b in text.encode()]

    def decode(self, ids):
        return "".join(chr(i - 10) if 10 <= i < 138 else "?" for i in ids)


@pytest.fixture(scope="module")
def setup(tiny_model_dir):
    model = load_model(tiny_model_dir, device="cpu", dtype=torch.float32, max_seq_len=256)
    cfg = EngineConfig(
        block_size=8,
        num_gpu_blocks=128,
        scheduler=SchedulerConfig(max_num_batched_tokens=32, chunked_prefill=True),
    )
    engine = AsyncEngine(LLMEngine(model, cfg))
    tok = ByteTokenizer()
    client = TestClient(create_app(engine, tok))
    yield model, tok, client
    engine.shutdown()


def test_completion_matches_offline_greedy(setup):
    model, tok, client = setup
    r = client.post("/v1/completions", json={"prompt": "hello world", "max_tokens": 12})
    assert r.status_code == 200
    body = r.json()
    ref = greedy_generate(model, tok.encode("hello world"), 12)
    assert body["choices"][0]["text"] == tok.decode(ref)
    assert body["object"] == "text_completion"


def test_streaming_sse_reassembles_to_full_text(setup):
    model, tok, client = setup
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10, "stream": True}
    pieces, finish = [], None
    with client.stream("POST", "/v1/chat/completions", json=req) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [ln for ln in r.iter_lines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    for ln in lines[:-1]:
        c = json.loads(ln[6:])
        assert c["object"] == "chat.completion.chunk"
        pieces.append(c["choices"][0]["delta"]["content"])
        finish = c["choices"][0]["finish_reason"] or finish
    full = client.post("/v1/chat/completions", json={**req, "stream": False}).json()
    assert "".join(pieces) == full["choices"][0]["message"]["content"]
    assert finish in ("stop", "length")


def test_concurrent_requests_are_batched_and_correct(setup):
    model, tok, client = setup
    prompts = [f"request number {i}" for i in range(6)]
    with ThreadPoolExecutor(6) as ex:
        bodies = list(
            ex.map(
                lambda p: client.post("/v1/completions", json={"prompt": p, "max_tokens": 8}),
                prompts,
            )
        )
    for p, r in zip(prompts, bodies, strict=True):
        assert r.json()["choices"][0]["text"] == tok.decode(
            greedy_generate(model, tok.encode(p), 8)
        )


def test_models_and_health(setup):
    _, _, client = setup
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/v1/models").json()["data"][0]["id"] == "tinyserve"


def test_bad_request_returns_400(setup):
    _, _, client = setup
    r = client.post("/v1/completions", json={"prompt": "x", "max_tokens": 10_000})
    assert r.status_code == 400
