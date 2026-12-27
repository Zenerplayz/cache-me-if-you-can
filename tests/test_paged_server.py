import json
import sys
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engine.config import EngineConfig
from engine.events import EventLog
from engine.paged_server import PagedServer
from engine.request import Request
from sim.workload import build_act4_workload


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


def test_build_act4_workload():
    wl = build_act4_workload(seed=0, burst=4)
    assert wl.name == "act4_paged"
    assert len(wl.requests) == 9  # 5 baseline + 4 U7
    assert [r.user_id for r in wl.requests[:5]] == ["U1", "U2", "U3", "U4", "U5"]
    assert all(r.user_id == "U7" for r in wl.requests[5:])


def test_paged_matches_contiguous_greedy_and_frees_all_blocks(tmp_path: Path):
    model = _tiny_model()
    tok = _FakeTokenizer()
    cfg = EngineConfig(device="cpu", dtype="float32", max_new_tokens=32, seed=0)
    reqs = [
        Request("r0", "U1", "hi", max_tokens=6, arrival_s=0.0),
        Request("r1", "U3", "a" * 30, max_tokens=5, arrival_s=0.0),
        Request("r2", "U7", "bye", max_tokens=7, arrival_s=0.0),
    ]

    c_srv = PagedServer(cfg, mode="contiguous", model=model, tokenizer=tok)
    c_out = {}
    c_srv.run(reqs, on_result=lambda r: c_out.__setitem__(r.request.request_id, r.text))

    p_log = EventLog(
        events_path=tmp_path / "p_ev.jsonl",
        telemetry_path=tmp_path / "p_tk.jsonl",
    )
    p_srv = PagedServer(
        cfg, mode="paged", block_size=4, total_blocks=64, emitter=p_log, model=model, tokenizer=tok
    )
    p_out = {}
    p_srv.run(reqs, on_result=lambda r: p_out.__setitem__(r.request.request_id, r.text))
    p_log.close()

    # Exact greedy equivalence.
    assert p_out == c_out
    # Zero copy ops in paged mode; contiguous had torch.cat copies.
    assert p_srv.copy_ops == 0
    assert c_srv.copy_ops > 0
    # Every block returned to the free list.
    assert p_srv.pool.used_blocks == 0
    # Dramatically fewer wasted KV tokens in paged mode.
    assert p_srv.peak_waste_tokens < c_srv.peak_waste_tokens

    evs = [
        json.loads(line)
        for line in (tmp_path / "p_ev.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    assert any(e["type"] == "KV_ALLOC" for e in evs)
    assert any(e["type"] == "KV_FREE" for e in evs)
    tks = [
        json.loads(line)
        for line in (tmp_path / "p_tk.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    assert all("kv" in tk for tk in tks)
