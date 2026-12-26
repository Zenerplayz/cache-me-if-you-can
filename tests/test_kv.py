from types import SimpleNamespace

from engine.kv import kv_bytes_per_token, mib


def test_qwen_0_5b_kv_bytes_per_token():
    cfg = SimpleNamespace(
        num_hidden_layers=24,
        num_key_value_heads=2,
        num_attention_heads=14,
        hidden_size=896,
        head_dim=64,
    )
    assert kv_bytes_per_token(cfg, element_bytes=2) == 2 * 24 * 2 * 64 * 2
    assert kv_bytes_per_token(cfg) == 12288


def test_kv_helpers_fall_back_to_full_mha_and_hidden_size():
    cfg = SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, hidden_size=64)
    assert kv_bytes_per_token(cfg) == 2 * 2 * 4 * 16 * 2


def test_28k_prompt_kv_is_about_328_mib():
    cfg = SimpleNamespace(num_hidden_layers=24, num_key_value_heads=2, head_dim=64)
    assert abs(mib(28000 * kv_bytes_per_token(cfg)) - 328.125) < 1e-6
