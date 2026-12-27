import math
from collections import deque
from dataclasses import dataclass, field

import torch
from transformers.cache_utils import DynamicCache


@dataclass
class BlockTable:
    request_id: str
    block_size: int
    blocks: list[int] = field(default_factory=list)
    num_tokens: int = 0

    @property
    def capacity(self) -> int:
        return len(self.blocks) * self.block_size

    @property
    def slack_tokens(self) -> int:
        return self.capacity - self.num_tokens


class OutOfBlocksError(RuntimeError):
    """Raised when the KV BlockPool cannot satisfy a block allocation."""


class BlockPool:
    """Fixed-size paged KV cache pool backed by pre-allocated K/V tensors.

    Pool layout per tensor:
        (num_layers, total_blocks, num_kv_heads, block_size, head_dim)

    Each request owns a ``BlockTable`` listing its physical block IDs in logical
    sequence order. Blocks are allocated lazily as tokens arrive and returned to
    the free list in O(len(blocks)) on completion with zero tensor copying.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        total_blocks: int,
        block_size: int = 16,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
    ):
        if total_blocks < 1:
            raise ValueError(f"total_blocks must be >= 1, got {total_blocks}")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.dtype = dtype
        self.device = torch.device(device)

        shape = (num_layers, total_blocks, num_kv_heads, block_size, head_dim)
        self.k_pool = torch.empty(shape, dtype=dtype, device=self.device)
        self.v_pool = torch.empty(shape, dtype=dtype, device=self.device)
        self.free_blocks: deque[int] = deque(range(total_blocks))
        self.tables: dict[str, BlockTable] = {}

        elem_bytes = torch.empty((), dtype=dtype).element_size()
        self.pool_bytes = 2 * self.k_pool.numel() * elem_bytes
        self.bytes_per_block = 2 * num_layers * num_kv_heads * block_size * head_dim * elem_bytes
        self.peak_used_blocks = 0
        self.alloc_events = 0
        self.free_events = 0

    def blocks_needed(self, num_tokens: int) -> int:
        if num_tokens <= 0:
            return 0
        return math.ceil(num_tokens / self.block_size)

    def can_allocate(self, num_tokens: int) -> bool:
        return len(self.free_blocks) >= self.blocks_needed(num_tokens)

    @property
    def used_blocks(self) -> int:
        return self.total_blocks - len(self.free_blocks)

    @property
    def free_count(self) -> int:
        return len(self.free_blocks)

    def _pop_blocks(self, count: int) -> list[int]:
        if len(self.free_blocks) < count:
            raise OutOfBlocksError(
                f"Need {count} KV blocks, only {len(self.free_blocks)} free "
                f"(total={self.total_blocks}, block_size={self.block_size})"
            )
        out = [self.free_blocks.popleft() for _ in range(count)]
        self.peak_used_blocks = max(self.peak_used_blocks, self.used_blocks)
        return out

    def allocate(self, request_id: str, num_tokens: int) -> tuple[BlockTable, int]:
        """Allocate initial blocks for a new request. Returns (table, num_new_blocks)."""
        if request_id in self.tables:
            raise ValueError(f"Request {request_id} already has a block table")
        needed = self.blocks_needed(num_tokens)
        blocks = self._pop_blocks(needed)
        table = BlockTable(
            request_id=request_id,
            block_size=self.block_size,
            blocks=blocks,
            num_tokens=num_tokens,
        )
        self.tables[request_id] = table
        self.alloc_events += 1
        return table, len(blocks)

    def allocate_with_prefix(
        self, request_id: str, prefix_blocks: list[int], total_tokens: int
    ) -> tuple[BlockTable, list[int]]:
        """Attach shared ``prefix_blocks`` and allocate fresh blocks for the suffix.

        Returns ``(table, newly_allocated_blocks)``.
        """
        if request_id in self.tables:
            raise ValueError(f"Request {request_id} already has a block table")
        total_needed = self.blocks_needed(total_tokens)
        suffix_count = max(0, total_needed - len(prefix_blocks))
        new_blocks = self._pop_blocks(suffix_count) if suffix_count > 0 else []
        table = BlockTable(
            request_id=request_id,
            block_size=self.block_size,
            blocks=list(prefix_blocks) + new_blocks,
            num_tokens=total_tokens,
        )
        self.tables[request_id] = table
        if new_blocks:
            self.alloc_events += 1
        return table, new_blocks

    def return_blocks(self, block_ids: list[int]) -> int:
        """Return specific physical block IDs to the free list."""
        if not block_ids:
            return 0
        self.free_blocks.extend(block_ids)
        self.free_events += 1
        return len(block_ids)

    def grow_for_token(self, request_id: str) -> tuple[int, int]:
        """Reserve space for one more token lazily.

        Returns (token_pos, num_new_blocks_allocated).
        """
        table = self.tables[request_id]
        token_pos = table.num_tokens
        new_blocks = 0
        if token_pos >= table.capacity:
            table.blocks.extend(self._pop_blocks(1))
            new_blocks = 1
            self.alloc_events += 1
        table.num_tokens = token_pos + 1
        return token_pos, new_blocks

    def free(self, request_id: str) -> int:
        """Return all blocks owned by ``request_id`` to the free list. Returns freed count."""
        table = self.tables.pop(request_id, None)
        if table is None:
            return 0
        freed = len(table.blocks)
        self.free_blocks.extend(table.blocks)
        self.free_events += 1
        return freed

    def swap_out(self, request_id: str) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Copy a request's physical blocks from GPU pool to CPU RAM and free GPU blocks.

        Returns ``(k_cpu, v_cpu, num_tokens, freed_blocks)``.
        """
        table = self.tables[request_id]
        idx = torch.tensor(table.blocks, dtype=torch.long, device=self.device)
        k_cpu = self.k_pool[:, idx].detach().to("cpu", non_blocking=False).contiguous()
        v_cpu = self.v_pool[:, idx].detach().to("cpu", non_blocking=False).contiguous()
        num_tokens = table.num_tokens
        freed = self.free(request_id)
        return k_cpu, v_cpu, num_tokens, freed

    def swap_in(
        self,
        request_id: str,
        k_cpu: torch.Tensor,
        v_cpu: torch.Tensor,
        num_tokens: int,
    ) -> tuple[BlockTable, int]:
        """Allocate fresh GPU blocks and copy swapped CPU KV tensors back into the pool.

        Caller drops references to ``k_cpu`` / ``v_cpu`` afterward to free CPU RAM.
        """
        table, new_blocks = self.allocate(request_id, num_tokens)
        idx = torch.tensor(table.blocks, dtype=torch.long, device=self.device)
        self.k_pool[:, idx] = k_cpu.to(self.device, non_blocking=False)
        self.v_pool[:, idx] = v_cpu.to(self.device, non_blocking=False)
        return table, new_blocks

    # ---------- K/V tensor read & write ----------

    def write_prefill(self, request_id: str, cache: DynamicCache) -> None:
        """Copy a request's contiguous prefill DynamicCache into its paged blocks."""
        table = self.tables[request_id]
        bs = self.block_size
        n_tok = table.num_tokens
        for layer_idx, layer in enumerate(cache.layers):
            # layer.keys / layer.values shape: (1, num_kv_heads, seq_len, head_dim)
            k = layer.keys[0]
            v = layer.values[0]
            for logical_idx, phys_block in enumerate(table.blocks):
                start = logical_idx * bs
                end = min(start + bs, n_tok)
                if start >= n_tok:
                    break
                width = end - start
                self.k_pool[layer_idx, phys_block, :, :width, :] = k[:, start:end, :]
                self.v_pool[layer_idx, phys_block, :, :width, :] = v[:, start:end, :]

    def write_token(self, request_id: str, token_pos: int, cache: DynamicCache) -> None:
        """Write a single token's K/V (the last position in ``cache``) into its block slot."""
        table = self.tables[request_id]
        logical_idx = token_pos // self.block_size
        slot_idx = token_pos % self.block_size
        phys_block = table.blocks[logical_idx]
        for layer_idx, layer in enumerate(cache.layers):
            self.k_pool[layer_idx, phys_block, :, slot_idx, :] = layer.keys[0, :, -1, :]
            self.v_pool[layer_idx, phys_block, :, slot_idx, :] = layer.values[0, :, -1, :]

    def read_request_cache(self, request_id: str, seq_len: int | None = None) -> DynamicCache:
        """Gather a request's blocks into a DynamicCache of length ``seq_len``."""
        table = self.tables[request_id]
        n_tok = table.num_tokens if seq_len is None else seq_len
        if n_tok == 0:
            return DynamicCache()
        n_blocks = self.blocks_needed(n_tok)
        idx = torch.tensor(table.blocks[:n_blocks], dtype=torch.long, device=self.device)
        rows = []
        for layer_idx in range(self.num_layers):
            # (n_blocks, kv_heads, block_size, head_dim) -> (1, kv_heads, n_blocks*block_size, head_dim)
            k = (
                self.k_pool[layer_idx, idx]
                .permute(1, 0, 2, 3)
                .reshape(1, self.num_kv_heads, n_blocks * self.block_size, self.head_dim)
                [:, :, :n_tok, :]
                .contiguous()
            )
            v = (
                self.v_pool[layer_idx, idx]
                .permute(1, 0, 2, 3)
                .reshape(1, self.num_kv_heads, n_blocks * self.block_size, self.head_dim)
                [:, :, :n_tok, :]
                .contiguous()
            )
            rows.append((k, v))
        return DynamicCache(ddp_cache_data=rows)

    def stats(self) -> dict:
        used = self.used_blocks
        allocated_tokens = sum(t.num_tokens for t in self.tables.values())
        capacity_tokens = sum(t.capacity for t in self.tables.values())
        slack_tokens = capacity_tokens - allocated_tokens
        return {
            "block_size": self.block_size,
            "total_blocks": self.total_blocks,
            "used_blocks": used,
            "free_blocks": len(self.free_blocks),
            "peak_used_blocks": self.peak_used_blocks,
            "utilization": used / self.total_blocks if self.total_blocks else 0.0,
            "allocated_tokens": allocated_tokens,
            "capacity_tokens": capacity_tokens,
            "internal_frag_tokens": slack_tokens,
            "fragmentation_ratio": (
                slack_tokens / capacity_tokens if capacity_tokens else 0.0
            ),
            "pool_bytes": self.pool_bytes,
            "bytes_per_block": self.bytes_per_block,
            "alloc_events": self.alloc_events,
            "free_events": self.free_events,
        }
