import json
import sys
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engine.config import EngineConfig
from engine.events import EventLog
from engine.request import Request
from engine.unified_server import UnifiedServer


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


def test_unified_server_combines_all_mechanisms(tmp_path: Path):
    model = _tiny_model()
    tok = _FakeTokenizer()
    cfg = EngineConfig(device="cpu", dtype="float32", max_new_tokens=32, seed=0)
    shared = "abcdefghij" * 2  # 20 tokens -> chunked prefill + prefix cache!
    reqs = [
        Request("r0", "U4", shared + "111", max_tokens=5, arrival_s=0.0),
        Request("r1", "U8", shared + "222", max_tokens=5, arrival_s=0.0),
        Request("r2", "U9", "z" * 16, max_tokens=16, arrival_s=0.0, cancel_after_tokens=2),
        Request("r3", "U12", "s1", max_tokens=4, arrival_s=0.0),
        Request("r4", "U12", "s2", max_tokens=4, arrival_s=0.0),
        Request("r5", "U12", "s3", max_tokens=4, arrival_s=0.0),
    ]

    log = EventLog(events_path=tmp_path / "ev.jsonl", telemetry_path=tmp_path / "tk.jsonl")
    srv = UnifiedServer(
        cfg,
        block_size=4,
        total_blocks=48,
        chunk_size=8,
        max_active=2,
        max_queue_depth=4,
        max_per_user_queue=2,
        use_triton=False,
        emitter=log,
        model=model,
        tokenizer=tok,
    )
    results = []
    srv.run(reqs, on_result=results.append)
    log.close()

    stats = srv.stats()
    assert stats["completed_count"] >= 3
    assert stats["cancelled_count"] == 1
    assert stats["rejected_count"] >= 1
    assert stats["hits"] >= 1
    ev_types = {json.loads(l)["type"] for l in (tmp_path / "ev.jsonl").read_text("utf-8").splitlines() if l.strip()}
    assert {"PREFILL_CHUNK", "PREFIX_HIT", "CANCEL", "REJECT", "KV_ALLOC", "KV_FREE"}.issubset(ev_types)
