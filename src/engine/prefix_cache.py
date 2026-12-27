from collections import OrderedDict
from dataclasses import dataclass

from engine.kv_pool import BlockPool


@dataclass
class _PrefixNode:
    key: tuple[int, tuple[int, ...]]
    phys_block: int
    refcount: int = 1


class RadixPrefixCache:
    """Block-aligned prefix / radix cache over a paged ``BlockPool``.

    Each full ``block_size`` chunk is keyed by ``(parent_hash, block_tokens)``.
    Because the key chains from token 0, two requests match a block if and only
    if their entire prefix up to that block is token-for-token identical.

    - Active blocks (``refcount > 0``) are pinned by running requests.
    - Finished prefix blocks (``refcount == 0``) stay resident in ``evictable``
      in LRU order until evicted to satisfy a new allocation.
    """

    def __init__(self, pool: BlockPool):
        self.pool = pool
        self.block_size = pool.block_size
        self._nodes: dict[tuple[int, tuple[int, ...]], _PrefixNode] = {}
        self._by_block: dict[int, _PrefixNode] = {}
        self._evictable: OrderedDict[tuple[int, tuple[int, ...]], _PrefixNode] = OrderedDict()

        self.hits = 0
        self.misses = 0
        self.matched_blocks_total = 0
        self.matched_tokens_total = 0
        self.evictions = 0

    def _chain_keys(self, token_ids: list[int], max_blocks: int) -> list[tuple[int, tuple[int, ...]]]:
        bs = self.block_size
        keys = []
        parent = 0
        for bi in range(max_blocks):
            chunk = tuple(token_ids[bi * bs : (bi + 1) * bs])
            key = (parent, chunk)
            keys.append(key)
            parent = hash(key)
        return keys

    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], int]:
        """Find longest cached prefix, leaving at least 1 suffix token to prefill.

        Increments ``refcount`` on all matched blocks and removes them from LRU.
        Returns ``(matched_phys_blocks, matched_tokens)``.
        """
        bs = self.block_size
        max_full = (len(token_ids) - 1) // bs if len(token_ids) > 1 else 0
        if max_full <= 0:
            self.misses += 1
            return [], 0

        matched: list[int] = []
        for key in self._chain_keys(token_ids, max_full):
            node = self._nodes.get(key)
            if node is None:
                break
            if node.refcount == 0:
                self._evictable.pop(key, None)
            node.refcount += 1
            matched.append(node.phys_block)

        if matched:
            self.hits += 1
            self.matched_blocks_total += len(matched)
            self.matched_tokens_total += len(matched) * bs
        else:
            self.misses += 1
        return matched, len(matched) * bs

    def insert_blocks(
        self, token_ids: list[int], all_blocks: list[int], start_block_idx: int
    ) -> int:
        """Register newly prefilled full blocks into the prefix cache (refcount=1)."""
        bs = self.block_size
        # Only cache full blocks that belong to the prompt (never partial tail blocks).
        full_prompt_blocks = (len(token_ids) - 1) // bs if len(token_ids) > 1 else 0
        if full_prompt_blocks <= start_block_idx:
            return 0
        keys = self._chain_keys(token_ids, full_prompt_blocks)
        inserted = 0
        for bi in range(start_block_idx, full_prompt_blocks):
            key = keys[bi]
            phys = all_blocks[bi]
            if key in self._nodes:
                continue
            node = _PrefixNode(key=key, phys_block=phys, refcount=1)
            self._nodes[key] = node
            self._by_block[phys] = node
            inserted += 1
        return inserted

    def release(self, all_blocks: list[int]) -> list[int]:
        """Release a finished request's blocks.

        Cached prefix blocks drop ``refcount`` (moving to LRU if 0). Uncached
        tail/decode blocks are immediately returned to ``pool.free_blocks``.
        Returns the list of physical block IDs immediately returned to free_blocks.
        """
        unpooled: list[int] = []
        for phys in all_blocks:
            node = self._by_block.get(phys)
            if node is None:
                unpooled.append(phys)
                continue
            node.refcount -= 1
            if node.refcount <= 0:
                node.refcount = 0
                self._evictable[node.key] = node
                self._evictable.move_to_end(node.key)
        if unpooled:
            self.pool.return_blocks(unpooled)
        return unpooled

    def evict(self, needed: int) -> list[int]:
        """Evict up to ``needed`` unreferenced prefix blocks in LRU order."""
        evicted_ids: list[int] = []
        while len(evicted_ids) < needed and self._evictable:
            key, node = self._evictable.popitem(last=False)
            self._nodes.pop(key, None)
            self._by_block.pop(node.phys_block, None)
            evicted_ids.append(node.phys_block)
            self.evictions += 1
        if evicted_ids:
            self.pool.return_blocks(evicted_ids)
        return evicted_ids

    @property
    def cached_count(self) -> int:
        return len(self._evictable)

    @property
    def shared_count(self) -> int:
        return sum(1 for n in self._by_block.values() if n.refcount > 1)

    def stats(self) -> dict:
        total_lookups = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / total_lookups if total_lookups else 0.0,
            "matched_blocks": self.matched_blocks_total,
            "matched_tokens": self.matched_tokens_total,
            "cached_blocks": self.cached_count,
            "shared_blocks": self.shared_count,
            "evictions": self.evictions,
        }
