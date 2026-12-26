import time

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from engine.batching_server import BatchingServer
from engine.config import EngineConfig
from engine.events import EventLog
from engine.request import Request


class FakeTokenizer:
    eos_token_id = None

    def __call__(self, text, return_tensors="pt"):
        ids = [((sum(ord(c) for c in word) % 100) + 1) for word in text.split()] or [1]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{int(i)}" for i in ids)


def _tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    return Qwen2ForCausalLM(cfg).eval()


def _greedy_reference(model, tokenizer, prompt, max_tokens):
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"]
    mask = encoded["attention_mask"]
    generated = []
    with torch.inference_mode():
        cache = None
        next_input = input_ids
        for _ in range(max_tokens):
            out = model(
                input_ids=next_input,
                attention_mask=mask,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.cache
            token = int(out.logits[:, -1, :].argmax(dim=-1).item())
            generated.append(token)
            next_input = torch.tensor([[token]], dtype=torch.long)
            mask = torch.cat([mask, torch.ones((1, 1), dtype=mask.dtype)], dim=1)
    return tokenizer.decode(generated)


def _server(policy, **kwargs):
    model = kwargs.pop("model", None) or _tiny_model()
    tokenizer = kwargs.pop("tokenizer", None) or FakeTokenizer()
    return BatchingServer(
        EngineConfig(device="cpu", model_id="tiny-qwen2"),
        policy=policy,
        model=model,
        tokenizer=tokenizer,
        **kwargs,
    )


def _requests():
    return [
        Request("req-000-U1", "U1", "alpha beta gamma", max_tokens=5, arrival_s=0.0),
        Request("req-001-U2", "U2", "delta epsilon zeta eta theta iota", max_tokens=4, arrival_s=0.0),
        Request("req-002-U3", "U3", "kappa lambda", max_tokens=6, arrival_s=0.0),
    ]


def test_continuous_greedy_matches_sequential_and_tracks_slots():
    requests = _requests()
    emitter = EventLog(start_time=time.perf_counter())
    server = _server("continuous", emitter=emitter)
    results = []
    server.run(requests, on_result=results.append)

    assert len(results) == 3
    model, tokenizer = server.model, server.tokenizer
    for result in results:
        expected = _greedy_reference(
            model, tokenizer, result.request.prompt, result.request.max_tokens
        )
        assert result.text == expected
        assert result.output_tokens == result.request.max_tokens

    decode_ticks = [tk for tk in emitter.ticks if tk["ran"] and tk["ran"][0]["phase"] == "decode"]
    prefill_ticks = [tk for tk in emitter.ticks if tk["ran"] and tk["ran"][0]["phase"] == "prefill"]
    assert len(prefill_ticks) == 3
    assert all(tk["slots"] == 1 for tk in prefill_ticks)
    assert decode_ticks
    assert all(tk["slots"] == len(tk["ran"]) for tk in decode_ticks)
    assert any(len(tk["ran"]) >= 2 for tk in decode_ticks)
    stats = server.scheduler_stats()
    assert stats["prefill_steps"] == 3
    assert stats["idle_slot_steps"] == 0
    assert stats["slot_utilization"] == 1.0


def test_static_batches_lockstep_and_report_idle_slots():
    requests = [
        Request("req-000-U1", "U1", "alpha beta gamma", max_tokens=2, arrival_s=0.0),
        Request("req-001-U2", "U2", "delta epsilon zeta eta", max_tokens=4, arrival_s=0.0),
        Request("req-002-U3", "U3", "kappa lambda", max_tokens=4, arrival_s=0.0),
    ]
    emitter = EventLog(start_time=time.perf_counter())
    server = _server("static", batch_size=3, window_s=0.0, emitter=emitter)
    results = []
    server.run(requests, on_result=results.append)

    assert len(results) == 3
    for result in results:
        expected = _greedy_reference(
            server.model, server.tokenizer, result.request.prompt, result.request.max_tokens
        )
        assert result.text == expected

    stats = server.scheduler_stats()
    assert stats["prefill_steps"] == 3
    assert stats["decode_steps"] == 3
    assert len(stats["batches"]) == 1
    batch = stats["batches"][0]
    assert batch["slots"] == 3
    assert batch["requests"] == ["req-000-U1", "req-001-U2", "req-002-U3"]
    assert batch["slot_steps"] == 9
    assert batch["active_slot_steps"] == 7
    assert stats["idle_slot_steps"] == 2

    decode_ticks = [tk for tk in emitter.ticks if tk["ran"] and tk["ran"][0]["phase"] == "decode"]
    assert [len(tk["ran"]) for tk in decode_ticks] == [3, 2, 2]
    assert all(tk["slots"] == 3 for tk in decode_ticks)


def test_static_splits_into_batches_of_batch_size():
    requests = [
        Request(f"req-{i:03d}-U7", "U7", f"prompt {i} word", max_tokens=3, arrival_s=0.0)
        for i in range(5)
    ]
    server = _server("static", batch_size=2, window_s=0.0)
    results = []
    server.run(requests, on_result=results.append)
    assert len(results) == 5
    stats = server.scheduler_stats()
    assert [b["slots"] for b in stats["batches"]] == [2, 2, 1]
    assert [b["requests"] for b in stats["batches"]] == [
        ["req-000-U7", "req-001-U7"],
        ["req-002-U7", "req-003-U7"],
        ["req-004-U7"],
    ]
    assert stats["prefill_steps"] == 5
    assert stats["decode_steps"] == 6


def test_continuous_joins_mid_decode_without_waiting_for_batch():
    requests = [
        Request("req-000-U1", "U1", "alpha beta gamma", max_tokens=48, arrival_s=0.0),
        Request("req-001-U2", "U2", "delta epsilon zeta", max_tokens=2, arrival_s=0.01),
    ]
    emitter = EventLog(start_time=time.perf_counter())
    server = _server("continuous", batch_size=4, emitter=emitter)
    results = []
    server.run(requests, on_result=results.append)

    assert [r.request.request_id for r in results] == ["req-001-U2", "req-000-U1"]
    decode_ticks = [tk for tk in emitter.ticks if tk["ran"] and tk["ran"][0]["phase"] == "decode"]
    joined = [
        tk
        for tk in decode_ticks
        if {e["request_id"] for e in tk["ran"]} == {"req-000-U1", "req-001-U2"}
    ]
    assert joined, "the late arrival never joined the running decode batch"
    for tk in decode_ticks:
        assert tk["slots"] == len(tk["ran"])
    for result in results:
        expected = _greedy_reference(
            server.model, server.tokenizer, result.request.prompt, result.request.max_tokens
        )
        assert result.text == expected


def test_invalid_policy_and_params_are_rejected():
    with pytest.raises(ValueError):
        _server("round_robin")
    with pytest.raises(ValueError):
        _server("continuous", batch_size=0)
    with pytest.raises(ValueError):
        _server("continuous", window_s=-1.0)
