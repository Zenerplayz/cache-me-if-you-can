"""Fused PagedAttention decode kernel in Triton (plus a PyTorch answer key).

Read this file top-to-bottom to build your mental model:
  1. `paged_attention_ref(...)`     — slow, crystal-clear PyTorch reference
  2. `_paged_attention_kernel(...)` — the Triton GPU kernel (same math, no copies!)
  3. `paged_attention_triton(...)`  — tiny Python launcher that picks the GPU grid

Shapes (matching one layer slice of `src/engine/kv_pool.py`):
  q:           [B, H_q, D]                      (1 new token per active user)
  k_pool:      [num_blocks, H_kv, block_size, D] (pre-allocated KV rack on GPU)
  v_pool:      [num_blocks, H_kv, block_size, D]
  block_table: [B, max_blocks]  (int32)          (each user's list of block IDs)
  seq_lens:    [B]              (int32)          (true token count per user)
  out:         [B, H_q, D]

Qwen2.5-0.5B values:
  H_q = 14, H_kv = 2 (so 7 query heads share 1 KV head — GQA),
  D = 64, block_size = 16.
"""

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


# =====================================================================
# 1. THE ANSWER KEY (Pure PyTorch — easy to read, slow on GPU)
# =====================================================================
def paged_attention_ref(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Exact reference math: gather blocks per user and run standard softmax(QK^T)V."""
    batch_size, num_q_heads, head_dim = q.shape
    num_kv_heads = k_pool.shape[1]
    block_size = k_pool.shape[2]
    num_groups = num_q_heads // num_kv_heads
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)
    for b in range(batch_size):
        seq_len = int(seq_lens[b].item())
        num_blks = math.ceil(seq_len / block_size)
        phys_ids = block_table[b, :num_blks].long()

        # Gather non-adjacent blocks into a temporary contiguous K/V tensor
        # (THIS copy is the exact thing our Triton kernel eliminates!)
        # k_pool[phys_ids]: [num_blks, H_kv, block_size, D]
        k = k_pool[phys_ids].permute(1, 0, 2, 3).reshape(num_kv_heads, num_blks * block_size, head_dim)
        v = v_pool[phys_ids].permute(1, 0, 2, 3).reshape(num_kv_heads, num_blks * block_size, head_dim)
        k = k[:, :seq_len, :].float()
        v = v[:, :seq_len, :].float()

        for h in range(num_q_heads):
            kv_h = h // num_groups
            qh = q[b, h].float()                      # [D]
            scores = torch.matmul(k[kv_h], qh) * sm_scale  # [seq_len]
            probs = torch.softmax(scores, dim=-1)     # [seq_len]
            out[b, h] = torch.matmul(probs, v[kv_h]).to(q.dtype)
    return out


# =====================================================================
# 2. THE FUSED TRITON KERNEL (Runs directly on the GPU — zero copies!)
# =====================================================================
if HAS_TRITON:

    @triton.jit
    def _paged_attention_kernel(
        # Tensor pointers (raw GPU memory addresses)
        q_ptr,
        k_pool_ptr,
        v_pool_ptr,
        block_table_ptr,
        seq_lens_ptr,
        out_ptr,
        # Strides: "how many elements to jump when an index increases by 1"
        stride_qb, stride_qh,
        stride_kb, stride_kh, stride_kt,   # [block, kv_head, token_in_block, dim]
        stride_vb, stride_vh, stride_vt,
        stride_btb,                        # [batch, logical_block]
        stride_ob, stride_oh,
        # Scalar constants
        sm_scale,
        NUM_GROUPS: tl.constexpr,          # H_q // H_kv (7 for Qwen2.5-0.5B)
        BLOCK_SIZE: tl.constexpr,          # tokens per KV block (16)
        HEAD_DIM: tl.constexpr,            # vector size per head (64)
    ):
        # -------------------------------------------------------------
        # Step A: Who am I?
        # We launch a 2D grid of workers: (batch_size, num_q_heads).
        # For 13 users x 14 heads = 182 workers run simultaneously!
        # -------------------------------------------------------------
        b = tl.program_id(0)   # which user (0 .. B-1)
        h = tl.program_id(1)   # which query head (0 .. H_q-1)
        kv_h = h // NUM_GROUPS # which KV head this query head shares (GQA)

        # How many real tokens does this user have?
        seq_len = tl.load(seq_lens_ptr + b)
        num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)

        # Offsets [0, 1, 2, ..., HEAD_DIM - 1] and [0, 1, 2, ..., BLOCK_SIZE - 1]
        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, BLOCK_SIZE)

        # -------------------------------------------------------------
        # Step B: Load this user's tiny query vector q [HEAD_DIM].
        # Keep it in fp32 registers for accurate dot products.
        # -------------------------------------------------------------
        q_offs = b * stride_qb + h * stride_qh + offs_d
        q = tl.load(q_ptr + q_offs).to(tl.float32)

        # -------------------------------------------------------------
        # Step C: Initialize Online Softmax state (just 3 running vars!)
        #   m_i: largest attention score seen so far
        #   l_i: running denominator (sum of exp(score - m_i))
        #   acc: running numerator   (sum of exp(score - m_i) * V)
        #
        # At the end, the exact attention output is simply: acc / l_i
        # -------------------------------------------------------------
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        # -------------------------------------------------------------
        # Step D: Loop over this user's block table ONE BLOCK at a time.
        # Zero copying! We read K and V directly from their scattered
        # physical block slots in k_pool / v_pool.
        # -------------------------------------------------------------
        bt_row_ptr = block_table_ptr + b * stride_btb

        for logical_blk in range(0, num_blocks):
            # Look up the physical block ID in the pool (e.g. 0, 1, 2, 19)
            phys_blk = tl.load(bt_row_ptr + logical_blk)

            # Build 2D index offsets for this block: shape [BLOCK_SIZE, HEAD_DIM]
            k_offs = (
                phys_blk * stride_kb
                + kv_h * stride_kh
                + offs_t[:, None] * stride_kt
                + offs_d[None, :]
            )
            v_offs = (
                phys_blk * stride_vb
                + kv_h * stride_vh
                + offs_t[:, None] * stride_vt
                + offs_d[None, :]
            )

            # Load K [BLOCK_SIZE, HEAD_DIM] and V [BLOCK_SIZE, HEAD_DIM]
            k = tl.load(k_pool_ptr + k_offs).to(tl.float32)
            v = tl.load(v_pool_ptr + v_offs).to(tl.float32)

            # Dot product: score for each of the BLOCK_SIZE tokens in this block
            # qk shape: [BLOCK_SIZE]
            qk = tl.sum(k * q[None, :], axis=1) * sm_scale

            # Mask out unused tail slots in the LAST partial block!
            tok_idx = logical_blk * BLOCK_SIZE + offs_t
            qk = tl.where(tok_idx < seq_len, qk, -float("inf"))

            # Online softmax update (rescales old total if a new max appears)
            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        # -------------------------------------------------------------
        # Step E: Normalize and write out[b, h, :] back to GPU memory.
        # -------------------------------------------------------------
        out = acc / l_i
        out_offs = b * stride_ob + h * stride_oh + offs_d
        tl.store(out_ptr + out_offs, out.to(out_ptr.dtype.element_ty))


# =====================================================================
# 3. THE PYTHON LAUNCHER (Calls the Triton kernel in one line)
# =====================================================================
def paged_attention_triton(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Launch `_paged_attention_kernel` across all (batch, q_head) pairs."""
    if not HAS_TRITON:
        raise RuntimeError(
            "Triton is not installed. On Windows install `triton-windows`, "
            "or use `paged_attention_ref(...)`."
        )
    assert q.is_cuda, "paged_attention_triton requires CUDA tensors"
    batch_size, num_q_heads, head_dim = q.shape
    num_kv_heads = k_pool.shape[1]
    block_size = k_pool.shape[2]
    assert num_q_heads % num_kv_heads == 0
    assert (head_dim & (head_dim - 1)) == 0, "HEAD_DIM must be a power of 2 for this draft kernel"
    assert (block_size & (block_size - 1)) == 0, "BLOCK_SIZE must be a power of 2 for this draft kernel"

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    out = torch.empty_like(q)
    # 2D grid: one GPU program per (user, query_head).
    grid = (batch_size, num_q_heads)

    _paged_attention_kernel[grid](
        q, k_pool, v_pool, block_table, seq_lens, out,
        q.stride(0), q.stride(1),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        v_pool.stride(0), v_pool.stride(1), v_pool.stride(2),
        block_table.stride(0),
        out.stride(0), out.stride(1),
        sm_scale,
        NUM_GROUPS=num_q_heads // num_kv_heads,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
    )
    return out
