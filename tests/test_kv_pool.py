import sys
from pathlib import Path

import pytest
import torch
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engine.kv_pool import BlockPool, OutOfBlocksError


def _rand_cache(num_layers: int, num_kv_heads: int, seq_len: int, head_dim: int) -> DynamicCache:
    rows = [
        (
            torch.randn(1, num_kv_heads, seq_len, head_dim),
            torch.randn(1, num_kv_heads, seq_len, head_dim),
        )
        for _ in range(num_layers)
    ]
    return DynamicCache(ddp_cache_data=rows)


def test_block_pool_allocate_grow_free_and_roundtrip():
    pool = BlockPool(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        total_blocks=10,
        block_size=4,
        dtype=torch.float32,
        device="cpu",
    )
    assert pool.blocks_needed(0) == 0
    assert pool.blocks_needed(1) == 1
    assert pool.blocks_needed(4) == 1
    assert pool.blocks_needed(5) == 2

    # Allocate 6 tokens -> 2 blocks (capacity 8, slack 2).
    table, n = pool.allocate("r1", 6)
    assert n == 2
    assert table.capacity == 8
    assert table.slack_tokens == 2
    assert pool.used_blocks == 2

    src = _rand_cache(2, 2, 6, 4)
    pool.write_prefill("r1", src)
    got = pool.read_request_cache("r1")
    for li in range(2):
        assert torch.allclose(got.layers[li].keys, src.layers[li].keys)
        assert torch.allclose(got.layers[li].values, src.layers[li].values)

    # Growing to tokens 7 and 8 uses the existing block lazily (0 new blocks).
    for _ in range(2):
        pos, new_b = pool.grow_for_token("r1")
        assert new_b == 0
        tok_cache = _rand_cache(2, 2, pos + 1, 4)
        pool.write_token("r1", pos, tok_cache)

    # Token 9 crosses block boundary -> allocates 1 new block.
    pos, new_b = pool.grow_for_token("r1")
    assert pos == 8
    assert new_b == 1
    assert pool.used_blocks == 3

    # Free returns all 3 blocks immediately.
    freed = pool.free("r1")
    assert freed == 3
    assert pool.used_blocks == 0
    assert pool.free_count == 10


def test_block_pool_out_of_blocks():
    pool = BlockPool(
        num_layers=1,
        num_kv_heads=1,
        head_dim=2,
        total_blocks=2,
        block_size=4,
        dtype=torch.float32,
        device="cpu",
    )
    pool.allocate("r1", 8)  # uses both blocks
    assert not pool.can_allocate(1)
    with pytest.raises(OutOfBlocksError):
        pool.allocate("r2", 1)
