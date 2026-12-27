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
from engine.prefix_cache import RadixPrefixCache
from engine.prefix_server import PrefixServer
from engine.request import Request
from sim.workload import build_act6_workload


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


def test_radix_prefix_cache_match_release_and_lru_evict():
    pool = BlockPool(
        num_layers=1, num_kv_heads=1, head_dim=2, total_blocks=8, block_size=4, dtype=torch.float32, device="cpu"
    )
    cache = RadixPrefixCache(pool)
    toks_a = list(range(1, 11))  # 10 tokens -> 2 full blocks (0..3, 4..7) + tail (8..9)

    m, mt = cache.match_prefix(toks_a)
    assert m == [] and mt == 0
    table_a, _ = pool.allocate_with_prefix("a", m, len(toks_a))
    cache.insert_blocks(toks_a, table_a.blocks, start_block_idx=0)
    assert pool.used_blocks == 3

    # Request B shares the first 8 tokens, differs at token 9.
    toks_b = list(range(1, 9)) + [99, 100]
    m_b, mt_b = cache.match_prefix(toks_b)
    assert len(m_b) == 2 and mt_b == 8
    assert cache.shared_count == 2
    table_b, new_b = pool.allocate_with_prefix("b", m_b, len(toks_b))
    assert len(new_b) == 1  # only 1 tail block allocated!
    assert pool.used_blocks == 4

    # Release A: its unshared tail block frees immediately; shared blocks drop refcount to 1.
    freed_a = cache.release(table_a.blocks)
    assert len(freed_a) == 1
    assert cache.cached_count == 0
    # Release B: shared blocks drop refcount to 0 -> move to LRU evictable.
    freed_b = cache.release(table_b.blocks)
    assert len(freed_b) == 1
    assert cache.cached_count == 2

    # Evict 2 LRU blocks -> all 8 blocks free.
    evicted = cache.evict(2)
    assert len(evicted) == 2
    assert pool.used_blocks == 0


def test_build_act6_workload():
    wl = build_act6_workload(seed=0, twins=3)
    assert wl.name == "act6_prefix"
    assert [r.user_id for r in wl.requests] == ["U4", "U1", "U8", "U8", "U8", "U11"]


def test_prefix_server_radix_matches_none_greedy(tmp_path: Path):
    model = _tiny_model()
    tok = _FakeTokenizer()
    cfg = EngineConfig(device="cpu", dtype="float32", max_new_tokens=32, seed=0)
    shared = "abcdefghij" * 4  # 40 chars
    reqs = [
        Request("r0", "U4", shared + "111", max_tokens=5, arrival_s=0.0),
        Request("r1", "U8", shared + "222", max_tokens=5, arrival_s=0.0),
        Request("r2", "U11", shared + "333", max_tokens=5, arrival_s=0.05),
    ]

    n_srv = PrefixServer(cfg, mode="none", block_size=4, total_blocks=64, model=model, tokenizer=tok)
    n_out = {}
    n_srv.run(reqs, on_result=lambda r: n_out.__setitem__(r.request.request_id, r.text))

    r_log = EventLog(events_path=tmp_path / "r_ev.jsonl", telemetry_path=tmp_path / "r_tk.jsonl")
    r_srv = PrefixServer(
        cfg, mode="radix", block_size=4, total_blocks=64, emitter=r_log, model=model, tokenizer=tok
    )
    r_out = {}
    r_srv.run(reqs, on_result=lambda r: r_out.__setitem__(r.request.request_id, r.text))
    r_log.close()

    assert r_out == n_out
    assert r_srv.prefix_cache.hits >= 2
    assert r_srv.prefilled_tokens < n_srv.prefilled_tokens
    ev_types = {json.loads(l)["type"] for l in (tmp_path / "r_ev.jsonl").read_text("utf-8").splitlines() if l.strip()}
    assert "PREFIX_HIT" in ev_types
