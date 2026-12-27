import json
import sys
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv_pool import BlockPool
from engine.preempt_server import PreemptServer
from engine.request import Request
from sim.workload import build_act5_workload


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


def test_swap_out_and_swap_in_roundtrip():
    pool = BlockPool(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        total_blocks=6,
        block_size=4,
        dtype=torch.float32,
        device="cpu",
    )
    pool.allocate("r1", 7)  # 2 blocks
    src_k = torch.randn(2, 2, 2, 4, 4)
    src_v = torch.randn(2, 2, 2, 4, 4)
    idx = torch.tensor(pool.tables["r1"].blocks, dtype=torch.long)
    pool.k_pool[:, idx] = src_k
    pool.v_pool[:, idx] = src_v

    k_cpu, v_cpu, num_tok, freed = pool.swap_out("r1")
    assert num_tok == 7
    assert freed == 2
    assert pool.used_blocks == 0
    assert k_cpu.device.type == "cpu"

    pool.swap_in("r1", k_cpu, v_cpu, num_tok)
    assert pool.used_blocks == 2
    new_idx = torch.tensor(pool.tables["r1"].blocks, dtype=torch.long)
    assert torch.allclose(pool.k_pool[:, new_idx], src_k)
    assert torch.allclose(pool.v_pool[:, new_idx], src_v)


def test_build_act5_workload():
    wl = build_act5_workload(seed=0)
    assert wl.name == "act5_preempt"
    assert [r.user_id for r in wl.requests] == ["U1", "U2", "U4", "U5"]


def test_preempt_recompute_and_swap_match_and_recover(tmp_path: Path):
    model = _tiny_model()
    tok = _FakeTokenizer()
    cfg = EngineConfig(device="cpu", dtype="float32", max_new_tokens=32, seed=0)
    # Tight pool: 10 blocks x 4 tok = 40 tok. r0 (12) + r1 (16) + r2 (20) = 48 > 40!
    reqs = [
        Request("r0", "U1", "a" * 12, max_tokens=5, arrival_s=0.0),
        Request("r1", "U2", "b" * 16, max_tokens=5, arrival_s=0.0),
        Request("r2", "U5", "c" * 20, max_tokens=4, arrival_s=0.0),
    ]

    r_log = EventLog(events_path=tmp_path / "r_ev.jsonl", telemetry_path=tmp_path / "r_tk.jsonl")
    r_srv = PreemptServer(
        cfg, mode="recompute", block_size=4, total_blocks=10, emitter=r_log, model=model, tokenizer=tok
    )
    r_out = {}
    r_srv.run(reqs, on_result=lambda r: r_out.__setitem__(r.request.request_id, r.text))
    r_log.close()

    s_log = EventLog(events_path=tmp_path / "s_ev.jsonl", telemetry_path=tmp_path / "s_tk.jsonl")
    s_srv = PreemptServer(
        cfg, mode="swap", block_size=4, total_blocks=10, emitter=s_log, model=model, tokenizer=tok
    )
    s_out = {}
    s_srv.run(reqs, on_result=lambda r: s_out.__setitem__(r.request.request_id, r.text))
    s_log.close()

    assert set(r_out) == {"r0", "r1", "r2"}
    assert set(s_out) == {"r0", "r1", "r2"}
    assert r_out == s_out
    assert r_srv.preemptions >= 1
    assert s_srv.preemptions >= 1
    assert r_srv.recomputed_tokens > 0
    assert s_srv.swapped_blocks > 0
    assert r_srv.pool.used_blocks == 0
    assert s_srv.pool.used_blocks == 0

    r_types = {json.loads(l)["type"] for l in (tmp_path / "r_ev.jsonl").read_text("utf-8").splitlines() if l.strip()}
    s_types = {json.loads(l)["type"] for l in (tmp_path / "s_ev.jsonl").read_text("utf-8").splitlines() if l.strip()}
    assert {"PREEMPT", "RECOMPUTE", "RESUME"}.issubset(r_types)
    assert {"PREEMPT", "SWAP_OUT", "SWAP_IN", "RESUME"}.issubset(s_types)
