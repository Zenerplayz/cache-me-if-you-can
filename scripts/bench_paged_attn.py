"""Micro-benchmark: pure-PyTorch paged_attention_ref vs fused Triton kernel.

Tests correctness (max abs error vs reference) and measures raw latency on
Qwen2.5-0.5B decode shapes (H_q=14, H_kv=2, head_dim=64, block_size=16).
"""

import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engine.paged_attention_triton import (
    HAS_TRITON,
    paged_attention_ref,
    paged_attention_triton,
)


def _time_cuda(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iters


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA not available.")
        return 1
    if not HAS_TRITON:
        print("Triton not installed. Run: .\\.venv\\Scripts\\python.exe -m pip install triton-windows")
        return 1

    import triton

    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | Triton {triton.__version__}")
    print()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_q_heads = 14
    num_kv_heads = 2
    head_dim = 64
    block_size = 16
    total_blocks = 1024

    torch.manual_seed(0)
    k_pool = torch.randn((total_blocks, num_kv_heads, block_size, head_dim), dtype=dtype, device=device)
    v_pool = torch.randn((total_blocks, num_kv_heads, block_size, head_dim), dtype=dtype, device=device)

    header = f"{'batch':>5} {'seq_len':>8} {'max_err':>9} {'ref_ms':>9} {'triton_ms':>10} {'speedup':>9}"
    print(header)
    print("-" * len(header))

    for batch_size, seq_len in [(1, 256), (4, 512), (8, 512), (13, 1024), (13, 1867)]:
        num_blks = math.ceil(seq_len / block_size)
        q = torch.randn((batch_size, num_q_heads, head_dim), dtype=dtype, device=device)
        # Random non-adjacent physical block IDs to stress scattered gather!
        perm = torch.randperm(total_blocks, device=device, dtype=torch.int32)
        block_table = torch.empty((batch_size, num_blks), dtype=torch.int32, device=device)
        for b in range(batch_size):
            offset = (b * 17) % (total_blocks - num_blks)
            block_table[b] = perm[offset : offset + num_blks]
        seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)

        ref_out = paged_attention_ref(q, k_pool, v_pool, block_table, seq_lens)
        tri_out = paged_attention_triton(q, k_pool, v_pool, block_table, seq_lens)
        max_err = (ref_out.float() - tri_out.float()).abs().max().item()

        ref_ms = _time_cuda(lambda: paged_attention_ref(q, k_pool, v_pool, block_table, seq_lens), warmup=3, iters=10)
        tri_ms = _time_cuda(lambda: paged_attention_triton(q, k_pool, v_pool, block_table, seq_lens), warmup=10, iters=50)
        speedup = ref_ms / tri_ms if tri_ms > 0 else 0.0

        print(f"{batch_size:>5} {seq_len:>8} {max_err:>9.5f} {ref_ms:>9.3f} {tri_ms:>10.3f} {speedup:>8.1f}x")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
