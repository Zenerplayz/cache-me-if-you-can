import torch
from transformers.cache_utils import DynamicCache


def seq_length(cache: DynamicCache) -> int:
    return int(cache.layers[0].keys.shape[-2])


def _pad_left(tensor: torch.Tensor, target_len: int) -> torch.Tensor:
    pad = target_len - int(tensor.shape[-2])
    if pad <= 0:
        return tensor
    return torch.nn.functional.pad(tensor, (0, 0, pad, 0))


def _from_rows(rows: list[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    return DynamicCache(ddp_cache_data=rows)


def merge_caches(caches: list[DynamicCache]) -> tuple[DynamicCache, int]:
    """Merge single-row caches into one batched cache, left-padding to the longest."""
    if not caches:
        raise ValueError("caches must not be empty")
    padded_len = max(seq_length(cache) for cache in caches)
    rows = []
    for layer_idx in range(len(caches[0].layers)):
        keys = torch.cat(
            [_pad_left(cache.layers[layer_idx].keys, padded_len) for cache in caches], dim=0
        )
        values = torch.cat(
            [_pad_left(cache.layers[layer_idx].values, padded_len) for cache in caches], dim=0
        )
        rows.append((keys, values))
    return _from_rows(rows), padded_len


def append_row(
    cache: DynamicCache, padded_len: int, row_cache: DynamicCache
) -> tuple[DynamicCache, int]:
    """Append one single-row cache as a new batch row, re-padding everything to the max."""
    row_len = seq_length(row_cache)
    new_len = max(padded_len, row_len)
    rows = []
    for layer_idx in range(len(cache.layers)):
        keys = torch.cat(
            [
                _pad_left(cache.layers[layer_idx].keys, new_len),
                _pad_left(row_cache.layers[layer_idx].keys, new_len),
            ],
            dim=0,
        )
        values = torch.cat(
            [
                _pad_left(cache.layers[layer_idx].values, new_len),
                _pad_left(row_cache.layers[layer_idx].values, new_len),
            ],
            dim=0,
        )
        rows.append((keys, values))
    return _from_rows(rows), new_len


def drop_rows(cache: DynamicCache, keep: list[int]) -> DynamicCache | None:
    if not keep:
        return None
    index = torch.tensor(keep, dtype=torch.long, device=cache.layers[0].keys.device)
    rows = [
        (
            layer.keys.index_select(0, index),
            layer.values.index_select(0, index),
        )
        for layer in cache.layers
    ]
    return _from_rows(rows)


def build_decode_inputs(
    padded_len: int,
    true_lens: list[int],
    last_tokens: list[int],
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    """Inputs for one batched decode step over a left-padded cache of length padded_len."""
    batch = len(true_lens)
    if len(last_tokens) != batch:
        raise ValueError("true_lens and last_tokens must have the same length")
    mask = torch.zeros((batch, padded_len + 1), dtype=torch.long, device=device)
    for row, true_len in enumerate(true_lens):
        mask[row, padded_len - true_len :] = 1
    return {
        "input_ids": torch.tensor(last_tokens, dtype=torch.long, device=device).unsqueeze(1),
        "attention_mask": mask,
        "position_ids": torch.tensor(true_lens, dtype=torch.long, device=device).unsqueeze(1),
        "cache_position": torch.tensor([padded_len], dtype=torch.long, device=device),
    }
