import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engine.chunked_server import ChunkedPrefillServer
from engine.config import EngineConfig
from engine.events import EventLog
from engine.request import Request
from sim.workload import ACT3_BOMB_ARRIVAL_S, build_act3_workload


class _FakeEncoded:
    def __init__(self, ids: list[int]):
        self.input_ids = torch.tensor([ids], dtype=torch.long)


class _FakeTokenizer:
    eos_token_id = 999

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [1 + (ord(ch) % 29) for ch in text]
        return _FakeEncoded(ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return ",".join(str(i) for i in ids)


def _tiny_model() -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    return Qwen2ForCausalLM(cfg).eval()


def test_build_act3_workload():
    wl = build_act3_workload(seed=0, bomb_docs=20)
    assert wl.name == "act3_chunked"
    assert [r.user_id for r in wl.requests] == ["U1", "U2", "U4", "U5", "U3"]
    assert wl.requests[-1].arrival_s == ACT3_BOMB_ARRIVAL_S
    assert len(wl.requests[-1].prompt) > len(wl.requests[0].prompt)

    wl2 = build_act3_workload(seed=0, bomb_docs=20)
    assert [r.prompt for r in wl.requests] == [r.prompt for r in wl2.requests]

    with pytest.raises(ValueError):
        build_act3_workload(bomb_docs=0)
    with pytest.raises(ValueError):
        build_act3_workload(bomb_arrival_s=-0.1)


def test_chunked_matches_full_greedy_and_interleaves_decode(tmp_path: Path):
    model = _tiny_model()
    tok = _FakeTokenizer()
    cfg = EngineConfig(device="cpu", dtype="float32", max_new_tokens=32, seed=0)
    reqs = [
        Request("r0", "U1", "hello world", max_tokens=8, arrival_s=0.0),
        Request("r1", "U3", "x" * 20, max_tokens=4, arrival_s=0.0),
    ]

    full_log = EventLog(
        events_path=tmp_path / "full_ev.jsonl",
        telemetry_path=tmp_path / "full_tk.jsonl",
    )
    full_srv = ChunkedPrefillServer(
        cfg, chunk_size=None, emitter=full_log, model=model, tokenizer=tok
    )
    full_out = {}
    full_srv.run(reqs, on_result=lambda r: full_out.__setitem__(r.request.request_id, r.text))
    full_log.close()

    chunk_log = EventLog(
        events_path=tmp_path / "chunk_ev.jsonl",
        telemetry_path=tmp_path / "chunk_tk.jsonl",
    )
    chunk_srv = ChunkedPrefillServer(
        cfg, chunk_size=5, emitter=chunk_log, model=model, tokenizer=tok
    )
    chunk_out = {}
    chunk_srv.run(reqs, on_result=lambda r: chunk_out.__setitem__(r.request.request_id, r.text))
    chunk_log.close()

    # Exact greedy equivalence.
    assert chunk_out == full_out

    # Chunked mode emits PREFILL_CHUNK events and uses multiple prefill steps for r1.
    import json

    all_chunk_events = [
        json.loads(line)
        for line in (tmp_path / "chunk_ev.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    chunk_events = [e for e in all_chunk_events if e["type"] == "PREFILL_CHUNK"]
    r1_chunks = [e for e in chunk_events if e["request_id"] == "r1"]
    assert len(r1_chunks) == 4  # 20 tokens / chunk_size 5
    assert [e["data"]["chunk"] for e in r1_chunks] == [1, 2, 3, 4]
    assert all(e["data"]["chunks_total"] == 4 for e in r1_chunks)

    # Full mode ran r1 in a single prefill step.
    assert full_srv.prefill_steps == 2
    assert chunk_srv.prefill_steps > full_srv.prefill_steps
