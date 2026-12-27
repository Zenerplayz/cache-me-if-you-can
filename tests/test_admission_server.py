import json
import sys
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engine.admission_server import AdmissionServer
from engine.config import EngineConfig
from engine.events import EventLog
from engine.request import Request
from sim.workload import build_act7_workload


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


def test_build_act7_workload():
    wl = build_act7_workload(seed=0, storm=5)
    assert wl.name == "act7_admission"
    users = [r.user_id for r in wl.requests]
    assert users[:3] == ["U1", "U6", "U9"]
    assert users[3:8] == ["U12"] * 5
    assert users[8:] == ["U1", "U4"]
    assert wl.requests[2].cancel_after_tokens == 4


def test_guarded_rejects_storm_cancels_u9_and_frees_blocks(tmp_path: Path):
    model = _tiny_model()
    tok = _FakeTokenizer()
    cfg = EngineConfig(device="cpu", dtype="float32", max_new_tokens=32, seed=0)
    reqs = [
        Request("r0", "U1", "hi", max_tokens=6, arrival_s=0.0),
        Request("r1", "U9", "a" * 20, max_tokens=16, arrival_s=0.0, cancel_after_tokens=3),
        Request("r2", "U12", "s1", max_tokens=4, arrival_s=0.0),
        Request("r3", "U12", "s2", max_tokens=4, arrival_s=0.0),
        Request("r4", "U12", "s3", max_tokens=4, arrival_s=0.0),
        Request("r5", "U12", "s4", max_tokens=4, arrival_s=0.0),
        Request("r6", "U4", "good", max_tokens=4, arrival_s=0.0),
    ]

    o_srv = AdmissionServer(
        cfg, mode="open", block_size=4, total_blocks=64, max_active=2, model=model, tokenizer=tok
    )
    o_res = []
    o_srv.run(reqs, on_result=o_res.append)

    g_log = EventLog(events_path=tmp_path / "g_ev.jsonl", telemetry_path=tmp_path / "g_tk.jsonl")
    g_srv = AdmissionServer(
        cfg,
        mode="guarded",
        block_size=4,
        total_blocks=64,
        max_active=2,
        max_queue_depth=4,
        max_per_user_queue=2,
        emitter=g_log,
        model=model,
        tokenizer=tok,
    )
    g_res = []
    g_srv.run(reqs, on_result=g_res.append)
    g_log.close()

    assert o_srv.rejected_count == 0 and o_srv.cancelled_count == 0
    assert g_srv.rejected_count >= 2
    assert g_srv.cancelled_count == 1
    assert g_srv.pool.used_blocks == 0
    assert g_srv.prefill_steps + g_srv.decode_steps < o_srv.prefill_steps + o_srv.decode_steps

    ev_types = {json.loads(l)["type"] for l in (tmp_path / "g_ev.jsonl").read_text("utf-8").splitlines() if l.strip()}
    assert {"REJECT", "CANCEL", "KV_FREE"}.issubset(ev_types)
