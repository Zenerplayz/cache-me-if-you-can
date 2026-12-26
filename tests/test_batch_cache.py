import torch
from transformers.cache_utils import DynamicCache

from engine.batch_cache import append_row, build_decode_inputs, drop_rows, merge_caches, seq_length


def _cache(seq_lens_by_layer: list[list[int]], heads: int = 2, head_dim: int = 4, base: int = 0):
    rows = []
    for layer_idx, lens in enumerate(seq_lens_by_layer):
        keys = torch.stack(
            [
                torch.arange(length, dtype=torch.float32).view(1, 1, length, 1).expand(1, heads, length, head_dim)
                + base
                + layer_idx * 100
                + row * 1000
                for row, length in enumerate(lens)
            ],
            dim=0,
        )
        values = keys + 0.5
        rows.append((keys, values))
    return DynamicCache(ddp_cache_data=rows)


def _single(seq_len: int, value: float):
    keys = torch.full((1, 2, seq_len, 4), value)
    values = torch.full((1, 2, seq_len, 4), value + 0.5)
    return DynamicCache(ddp_cache_data=[(keys.clone(), values.clone()), (keys.clone() + 1, values.clone() + 1)])


def test_seq_length_reads_key_dim():
    assert seq_length(_single(7, 1.0)) == 7


def test_merge_caches_left_pads_to_longest():
    a = _single(3, 1.0)
    b = _single(5, 2.0)
    merged, padded_len = merge_caches([a, b])
    assert padded_len == 5
    assert seq_length(merged) == 5
    for layer_idx in range(2):
        keys = merged.layers[layer_idx].keys
        assert keys.shape == (2, 2, 5, 4)
        assert torch.all(keys[0, :, :2, :] == 0)
        assert torch.all(keys[0, :, 2:, :] == 1.0 + layer_idx)
        assert torch.all(keys[1] == 2.0 + layer_idx)


def test_merge_caches_rejects_empty():
    try:
        merge_caches([])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_append_row_repads_existing_rows():
    merged, padded_len = merge_caches([_single(3, 1.0), _single(2, 2.0)])
    assert padded_len == 3
    bigger, new_len = append_row(merged, padded_len, _single(6, 3.0))
    assert new_len == 6
    assert seq_length(bigger) == 6
    for layer_idx in range(2):
        keys = bigger.layers[layer_idx].keys
        assert keys.shape == (3, 2, 6, 4)
        assert torch.all(keys[0, :, :3, :] == 0)
        assert torch.all(keys[0, :, 3:, :] == 1.0 + layer_idx)
        assert torch.all(keys[1, :, :4, :] == 0)
        assert torch.all(keys[1, :, 4:, :] == 2.0 + layer_idx)
        assert torch.all(keys[2] == 3.0 + layer_idx)


def test_append_row_keeps_padding_when_new_row_is_short():
    merged, padded_len = merge_caches([_single(4, 1.0)])
    appended, new_len = append_row(merged, padded_len, _single(2, 2.0))
    assert new_len == 4
    for layer_idx in range(2):
        keys = appended.layers[layer_idx].keys
        assert keys.shape == (2, 2, 4, 4)
        assert torch.all(keys[1, :, :2, :] == 0)
        assert torch.all(keys[1, :, 2:, :] == 2.0 + layer_idx)


def test_drop_rows_keeps_selected_batch_rows():
    merged, _ = merge_caches([_single(2, 1.0), _single(2, 2.0), _single(2, 3.0)])
    dropped = drop_rows(merged, [0, 2])
    assert dropped is not None
    for layer_idx in range(2):
        keys = dropped.layers[layer_idx].keys
        assert keys.shape[0] == 2
        assert torch.all(keys[0] == 1.0 + layer_idx)
        assert torch.all(keys[1] == 3.0 + layer_idx)
    assert drop_rows(merged, []) is None


def test_build_decode_inputs_mask_positions_and_cache_position():
    args = build_decode_inputs(5, [5, 2, 4], [11, 7, 3], "cpu")
    assert args["input_ids"].tolist() == [[11], [7], [3]]
    assert args["cache_position"].tolist() == [5]
    assert args["position_ids"].tolist() == [[5], [2], [4]]
    mask = args["attention_mask"]
    assert mask.shape == (3, 6)
    assert mask[0].tolist() == [1, 1, 1, 1, 1, 1]
    assert mask[1].tolist() == [0, 0, 0, 1, 1, 1]
    assert mask[2].tolist() == [0, 1, 1, 1, 1, 1]


def test_build_decode_inputs_rejects_mismatched_lengths():
    try:
        build_decode_inputs(3, [3, 2], [1], "cpu")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
