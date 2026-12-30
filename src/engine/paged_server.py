import gc
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.batch_cache import append_row, build_decode_inputs, drop_rows, seq_length
from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import kv_bytes_per_token, mib
from engine.kv_pool import BlockPool
from engine.paged_attention_triton import HAS_TRITON, paged_attention_triton
from engine.request import Request, RequestResult

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


@dataclass
class _Row:
    request: Request
    submitted_at: float
    max_tokens: int
    prompt_tokens: int
    last_token: int
    generated: list[int]
    token_times: list[float]
    first_token_at: float
    cache: object = None

    @property
    def true_len(self) -> int:
        return self.prompt_tokens + max(0, len(self.generated) - 1)


class PagedServer:
    """Act 4 server: contiguous padded KV (before) vs paged BlockPool KV (after).

    Both modes use continuous scheduling. The only difference is KV memory layout:

    contiguous: stores all active requests in one left-padded DynamicCache grid
                (copied with ``torch.cat`` on every join/leave). Short requests
                carry empty padding up to the longest sequence in the batch.
    paged:      stores all KV in a pre-allocated fixed-size ``BlockPool`` indexed
                by per-request ``BlockTable`` lists. Blocks are allocated lazily
                and freed immediately with zero tensor copying.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        mode: str = "paged",
        block_size: int = 16,
        total_blocks: int = 512,
        emitter: EventLog | None = None,
        model=None,
        tokenizer=None,
    ):
        if mode not in ("contiguous", "paged", "paged_triton"):
            raise ValueError(f"Unknown mode: {mode}")
        if mode == "paged_triton" and not HAS_TRITON:
            raise RuntimeError(
                "mode='paged_triton' requires Triton. On Windows install `triton-windows`."
            )
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if total_blocks < 1:
            raise ValueError(f"total_blocks must be >= 1, got {total_blocks}")
        self.config = config or EngineConfig()
        self.mode = mode
        self.block_size = block_size
        self.total_blocks = total_blocks
        self.emitter = emitter

        torch.manual_seed(self.config.seed)
        self.device = torch.device(self.config.device)
        self._cuda = self.device.type == "cuda"
        self._total_vram_bytes = 0
        if self._cuda:
            torch.cuda.manual_seed_all(self.config.seed)
            self._total_vram_bytes = int(
                torch.cuda.get_device_properties(self.device).total_memory
            )
        if self.config.dtype not in _DTYPES:
            raise ValueError(f"Unsupported dtype: {self.config.dtype}")
        self.dtype = _DTYPES[self.config.dtype]
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else AutoTokenizer.from_pretrained(self.config.model_id)
        )
        self.model = (
            model
            if model is not None
            else AutoModelForCausalLM.from_pretrained(
                self.config.model_id, dtype=self.dtype
            )
        ).to(self.device)
        self.model.eval()
        self.eos_token_id = self.tokenizer.eos_token_id
        self.kv_bytes_per_token = kv_bytes_per_token(
            self.model.config, element_bytes=_DTYPE_BYTES[self.config.dtype]
        )
        self.weights_bytes = (
            int(torch.cuda.memory_allocated(self.device)) if self._cuda else 0
        )

        self.pool: BlockPool | None = None
        if self.mode in ("paged", "paged_triton"):
            cfg = self.model.config
            head_dim = getattr(
                cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads
            )
            self.pool = BlockPool(
                num_layers=cfg.num_hidden_layers,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=head_dim,
                total_blocks=total_blocks,
                block_size=block_size,
                dtype=self.dtype,
                device=self.device,
            )

        self._event_base = (
            emitter.start_time if emitter is not None else time.perf_counter()
        )
        self._rows: list[_Row] = []
        self._cache = None
        self._padded_len = 0
        self._step = 0

        self.prefill_steps = 0
        self.decode_steps = 0
        self.max_batch = 0
        self.peak_real_tokens = 0
        self.peak_reserved_tokens = 0
        self.peak_waste_tokens = 0
        self.copy_ops = 0

    def attach_emitter(self, emitter: EventLog) -> None:
        self.emitter = emitter
        self._event_base = emitter.start_time

    def _clock(self) -> float:
        return time.perf_counter() - self._event_base

    def _sleep_until(self, target_s: float) -> None:
        wait = target_s - self._clock()
        if wait > 0:
            time.sleep(wait)

    def _vram_snapshot(self) -> dict[str, int]:
        if not self._cuda:
            return {"allocated": 0, "reserved": 0, "total": 0}
        return {
            "allocated": int(torch.cuda.memory_allocated(self.device)),
            "reserved": int(torch.cuda.memory_reserved(self.device)),
            "total": self._total_vram_bytes,
        }

    def _kv_tick(self) -> dict | None:
        if self.pool is None:
            return None
        return {
            "used": self.pool.used_blocks,
            "total": self.pool.total_blocks,
            "shared": 0,
            "cached": 0,
        }

    def _emit(
        self,
        event_type: str,
        request: Request,
        data: dict,
        t: float | None = None,
        step: int | None = None,
    ) -> None:
        if self.emitter is None:
            return
        self.emitter.event(
            event_type, request.request_id, request.user_id, data, t=t, step=step
        )

    def _emit_tick(
        self, ran: list[dict], slots: int, started_at: float, finished_at: float
    ) -> None:
        if self.emitter is None:
            return
        payload = {
            "step": self._step,
            "ran": ran,
            "step_ms": round((finished_at - started_at) * 1000.0, 3),
            "slots": slots,
        }
        if self._cuda:
            payload["vram"] = self._vram_snapshot()
        kv = self._kv_tick()
        if kv is not None:
            payload["kv"] = kv
        self.emitter.tick(payload, t=finished_at - self._event_base)

    def warmup(self, max_new_tokens: int = 4) -> None:
        ids = self.tokenizer("Hello", return_tensors="pt").input_ids.to(self.device)
        with torch.inference_mode():
            outputs = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
            cache = outputs.cache
            next_token = int(outputs.logits[0, -1, :].argmax())
            for _ in range(max(0, max_new_tokens - 1)):
                token_tensor = torch.tensor([[next_token]], device=self.device)
                outputs = self.model(
                    input_ids=token_tensor,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = outputs.cache
                next_token = int(outputs.logits[0, -1, :].argmax())
            if self._cuda:
                torch.cuda.synchronize(self.device)
        del cache, outputs
        gc.collect()
        if self._cuda:
            torch.cuda.empty_cache()
        if self.mode == "paged_triton" and self._cuda and self.pool is not None:
            # Pre-compile the Triton kernel so JIT compile time is excluded from metrics.
            cfg = self.model.config
            hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
            q_w = torch.zeros((1, cfg.num_attention_heads, hd), dtype=self.dtype, device=self.device)
            bt_w = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
            sl_w = torch.ones((1,), dtype=torch.int32, device=self.device)
            paged_attention_triton(q_w, self.pool.k_pool[0], self.pool.v_pool[0], bt_w, sl_w)
            torch.cuda.synchronize(self.device)

    def _record_kv_snapshot(self) -> None:
        if not self._rows:
            return
        real = sum(r.true_len for r in self._rows)
        if self.mode == "contiguous":
            reserved = len(self._rows) * self._padded_len
        else:
            reserved = sum(
                self.pool.tables[r.request.request_id].capacity
                for r in self._rows
                if r.request.request_id in self.pool.tables
            )
        waste = max(0, reserved - real)
        self.peak_real_tokens = max(self.peak_real_tokens, real)
        self.peak_reserved_tokens = max(self.peak_reserved_tokens, reserved)
        self.peak_waste_tokens = max(self.peak_waste_tokens, waste)

    # ---------- main loop ----------

    def run(self, requests: list[Request], on_result=None) -> None:
        if self._cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        pending = sorted(requests, key=lambda r: r.arrival_s)
        self._rows = []
        self._cache = None
        self._padded_len = 0
        self._step = 0
        self.prefill_steps = 0
        self.decode_steps = 0
        self.max_batch = 0
        self.peak_real_tokens = 0
        self.peak_reserved_tokens = 0
        self.peak_waste_tokens = 0
        self.copy_ops = 0

        while True:
            if pending and pending[0].arrival_s <= self._clock():
                req = pending[0]
                # In paged mode, check block availability before admitting.
                if self.pool is not None:
                    est_tokens = len(self.tokenizer(req.prompt, return_tensors="pt").input_ids[0])
                    if not self.pool.can_allocate(est_tokens):
                        # Must decode to free blocks; if nothing active, fail cleanly.
                        if not self._rows:
                            raise RuntimeError(
                                f"Request {req.request_id} ({est_tokens} tok) exceeds empty KV pool "
                                f"({self.pool.total_blocks * self.pool.block_size} tok)"
                            )
                        for done in self._decode_tick():
                            self._deliver(done, on_result)
                        continue
                pending.pop(0)
                row, finished = self._prefill(req)
                if finished is not None:
                    self._deliver(finished, on_result)
                elif row is not None:
                    self._append_row(row)
                continue

            if not self._rows and not pending:
                break
            if not self._rows:
                self._sleep_until(pending[0].arrival_s)
                continue
            for done in self._decode_tick():
                self._deliver(done, on_result)

    @staticmethod
    def _deliver(result: RequestResult, on_result) -> None:
        if on_result is not None:
            on_result(result)

    # ---------- prefill ----------

    def _prefill(self, request: Request) -> tuple[_Row | None, RequestResult | None]:
        max_tokens = min(request.max_tokens, self.config.max_new_tokens)
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        submitted_at = time.perf_counter()
        self._emit(
            "ADMIT",
            request,
            {"max_tokens": max_tokens},
            t=submitted_at - self._event_base,
        )
        input_ids = self.tokenizer(request.prompt, return_tensors="pt").input_ids.to(
            self.device
        )
        prompt_tokens = int(input_ids.shape[1])
        self._emit(
            "PREFILL",
            request,
            {"prompt_tokens": prompt_tokens},
            t=time.perf_counter() - self._event_base,
        )

        if self.pool is not None:
            table, new_blocks = self.pool.allocate(request.request_id, prompt_tokens)
            self._emit(
                "KV_ALLOC",
                request,
                {
                    "blocks": new_blocks,
                    "used": self.pool.used_blocks,
                    "total": self.pool.total_blocks,
                    "block_ids": list(table.blocks),
                },
                t=time.perf_counter() - self._event_base,
            )

        step_started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
            cache = outputs.cache
            next_token = int(outputs.logits[0, -1, :].argmax())
            if self._cuda:
                torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        del outputs

        if self.pool is not None:
            self.pool.write_prefill(request.request_id, cache)
            del cache
            cache = None

        self._step += 1
        self.prefill_steps += 1
        piece = self.tokenizer.decode([next_token], skip_special_tokens=True)
        self._emit(
            "FIRST_TOKEN",
            request,
            {"index": 1, "piece": piece},
            t=now - self._event_base,
            step=self._step,
        )
        self._emit_tick(
            [
                {
                    "request_id": request.request_id,
                    "user_id": request.user_id,
                    "phase": "prefill",
                    "tokens": prompt_tokens,
                }
            ],
            slots=1,
            started_at=step_started,
            finished_at=now,
        )
        row = _Row(
            request=request,
            submitted_at=submitted_at,
            max_tokens=max_tokens,
            prompt_tokens=prompt_tokens,
            last_token=next_token,
            generated=[next_token],
            token_times=[now],
            first_token_at=now,
            cache=cache,
        )
        if max_tokens <= 1 or (
            self.eos_token_id is not None and next_token == self.eos_token_id
        ):
            reason = "eos" if next_token == self.eos_token_id else "max_tokens"
            return None, self._finish(row, reason, now)
        return row, None

    # ---------- append & decode ----------

    def _append_row(self, row: _Row) -> None:
        if self.mode == "contiguous":
            if self._cache is None:
                self._cache = row.cache
                self._padded_len = seq_length(self._cache)
            else:
                self._cache, self._padded_len = append_row(
                    self._cache, self._padded_len, row.cache
                )
                self.copy_ops += 1
            row.cache = None
        self._rows.append(row)
        self.max_batch = max(self.max_batch, len(self._rows))
        self._record_kv_snapshot()

    def _decode_tick(self) -> list[RequestResult]:
        if self.mode == "contiguous":
            return self._decode_tick_contiguous()
        if self.mode == "paged_triton":
            return self._decode_tick_paged_triton()
        return self._decode_tick_paged()

    def _decode_tick_contiguous(self) -> list[RequestResult]:
        rows = self._rows
        args = build_decode_inputs(
            self._padded_len,
            [row.true_len for row in rows],
            [row.last_token for row in rows],
            self.device,
        )
        step_started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(
                **args, cache=self._cache, use_cache=True, logits_to_keep=1
            )
            next_tokens = [int(t) for t in outputs.logits[:, -1, :].argmax(dim=-1)]
            if self._cuda:
                torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self._cache = outputs.cache
        del outputs
        self._padded_len += 1
        self._step += 1
        self._record_kv_snapshot()

        ran = []
        for row, token in zip(rows, next_tokens):
            row.generated.append(token)
            row.last_token = token
            row.token_times.append(now)
            piece = self.tokenizer.decode([token], skip_special_tokens=True)
            ran.append(
                {
                    "request_id": row.request.request_id,
                    "user_id": row.request.user_id,
                    "phase": "decode",
                    "tokens": 1,
                }
            )
            self._emit(
                "DECODE",
                row.request,
                {"index": len(row.generated), "piece": piece},
                t=now - self._event_base,
                step=self._step,
            )
        self._emit_tick(ran, slots=len(rows), started_at=step_started, finished_at=now)
        self.decode_steps += 1

        finished: list[RequestResult] = []
        keep: list[int] = []
        for i, row in enumerate(rows):
            eos = self.eos_token_id is not None and row.last_token == self.eos_token_id
            if eos or len(row.generated) >= row.max_tokens:
                reason = "eos" if eos else "max_tokens"
                finished.append(self._finish(row, reason, now))
            else:
                keep.append(i)
        if keep:
            if len(keep) != len(rows):
                self._cache = drop_rows(self._cache, keep)
                self.copy_ops += 1
            self._rows = [rows[i] for i in keep]
        else:
            self._cache = None
            self._padded_len = 0
            self._rows = []
        return finished

    def _decode_tick_paged(self) -> list[RequestResult]:
        """Pure-PyTorch paged decode using BlockPool + per-request BlockTables.

        Note: production engines (vLLM/SGLang) use a fused CUDA/Triton kernel to
        read non-adjacent blocks directly. Here we gather each request's blocks
        from the pool cleanly so the exact block-table logic stays inspectable
        and zero-dependency.
        """
        rows = self._rows
        pool = self.pool
        assert pool is not None

        step_started = time.perf_counter()
        ran = []
        next_tokens: list[int] = []
        with torch.inference_mode():
            for row in rows:
                rid = row.request.request_id
                seq_len = row.true_len
                req_cache = pool.read_request_cache(rid, seq_len=seq_len)
                token_tensor = torch.tensor([[row.last_token]], device=self.device)
                outputs = self.model(
                    input_ids=token_tensor,
                    cache=req_cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                token = int(outputs.logits[0, -1, :].argmax())
                next_tokens.append(token)
                # Lazily reserve a new block only if crossing a block_size boundary.
                pos, new_blocks = pool.grow_for_token(rid)
                pool.write_token(rid, pos, outputs.cache)
                del outputs, req_cache
                if new_blocks > 0:
                    new_ids = pool.tables[rid].blocks[-new_blocks:]
                    self._emit(
                        "KV_ALLOC",
                        row.request,
                        {
                            "blocks": new_blocks,
                            "used": pool.used_blocks,
                            "total": pool.total_blocks,
                            "block_ids": list(new_ids),
                        },
                        t=time.perf_counter() - self._event_base,
                    )
            if self._cuda:
                torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self._step += 1
        self._record_kv_snapshot()

        for row, token in zip(rows, next_tokens):
            row.generated.append(token)
            row.last_token = token
            row.token_times.append(now)
            piece = self.tokenizer.decode([token], skip_special_tokens=True)
            ran.append(
                {
                    "request_id": row.request.request_id,
                    "user_id": row.request.user_id,
                    "phase": "decode",
                    "tokens": 1,
                }
            )
            self._emit(
                "DECODE",
                row.request,
                {"index": len(row.generated), "piece": piece},
                t=now - self._event_base,
                step=self._step,
            )
        self._emit_tick(ran, slots=len(rows), started_at=step_started, finished_at=now)
        self.decode_steps += 1

        finished: list[RequestResult] = []
        keep: list[_Row] = []
        for row in rows:
            eos = self.eos_token_id is not None and row.last_token == self.eos_token_id
            if eos or len(row.generated) >= row.max_tokens:
                reason = "eos" if eos else "max_tokens"
                finished.append(self._finish(row, reason, now))
            else:
                keep.append(row)
        self._rows = keep
        return finished

    def _decode_tick_paged_triton(self) -> list[RequestResult]:
        """Batched paged decode using our fused Triton PagedAttention kernel.

        Zero block-gathering copies and one batched forward pass across all active
        users — combining paged KV memory savings with fast batched decode.
        """
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        rows = self._rows
        pool = self.pool
        assert pool is not None
        batch_size = len(rows)

        step_started = time.perf_counter()

        # 1. Lazily grow block tables for the 1 new token per active user.
        phys_blocks: list[int] = []
        slot_idxs: list[int] = []
        positions: list[int] = []
        seq_lens_list: list[int] = []
        for row in rows:
            rid = row.request.request_id
            pos, new_blocks = pool.grow_for_token(rid)
            if new_blocks > 0:
                new_ids = pool.tables[rid].blocks[-new_blocks:]
                self._emit(
                    "KV_ALLOC",
                    row.request,
                    {
                        "blocks": new_blocks,
                        "used": pool.used_blocks,
                        "total": pool.total_blocks,
                        "block_ids": list(new_ids),
                    },
                    t=time.perf_counter() - self._event_base,
                )
            table = pool.tables[rid]
            phys_blocks.append(table.blocks[pos // pool.block_size])
            slot_idxs.append(pos % pool.block_size)
            positions.append(pos)
            seq_lens_list.append(table.num_tokens)

        # 2. Build padded int32 block_table [B, max_blocks] for the Triton kernel.
        max_blks = max(len(pool.tables[r.request.request_id].blocks) for r in rows)
        bt = torch.zeros((batch_size, max_blks), dtype=torch.int32, device=self.device)
        for b, row in enumerate(rows):
            blks = pool.tables[row.request.request_id].blocks
            bt[b, : len(blks)] = torch.tensor(blks, dtype=torch.int32, device=self.device)

        input_ids = torch.tensor([[r.last_token] for r in rows], dtype=torch.long, device=self.device)
        position_ids = torch.tensor([[p] for p in positions], dtype=torch.long, device=self.device)
        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=self.device)
        phys_t = torch.tensor(phys_blocks, dtype=torch.long, device=self.device)
        slot_t = torch.tensor(slot_idxs, dtype=torch.long, device=self.device)

        cfg = self.model.config
        num_q_heads = cfg.num_attention_heads
        num_kv_heads = cfg.num_key_value_heads
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // num_q_heads)

        # 3. Run one batched forward pass over all Qwen2 decoder layers.
        with torch.inference_mode():
            hidden = self.model.model.embed_tokens(input_ids)  # [B, 1, hidden]
            cos, sin = self.model.model.rotary_emb(hidden, position_ids)
            for layer_idx, layer in enumerate(self.model.model.layers):
                residual = hidden
                h = layer.input_layernorm(hidden)
                attn = layer.self_attn
                q = attn.q_proj(h).view(batch_size, 1, num_q_heads, head_dim).transpose(1, 2)
                k = attn.k_proj(h).view(batch_size, 1, num_kv_heads, head_dim).transpose(1, 2)
                v = attn.v_proj(h).view(batch_size, 1, num_kv_heads, head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)

                # Write the 1 new token's (K, V) straight into k_pool / v_pool.
                pool.k_pool[layer_idx, phys_t, :, slot_t, :] = k[:, :, 0, :]
                pool.v_pool[layer_idx, phys_t, :, slot_t, :] = v[:, :, 0, :]

                # Fused Triton PagedAttention across all active users & heads!
                attn_out = paged_attention_triton(
                    q[:, :, 0, :].contiguous(),
                    pool.k_pool[layer_idx],
                    pool.v_pool[layer_idx],
                    bt,
                    seq_lens,
                    sm_scale=attn.scaling,
                )
                hidden = residual + attn.o_proj(attn_out.reshape(batch_size, 1, -1))
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

            hidden = self.model.model.norm(hidden)
            logits = self.model.lm_head(hidden)
            next_tokens = [int(t) for t in logits[:, 0, :].argmax(dim=-1)]
            if self._cuda:
                torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self._step += 1
        self._record_kv_snapshot()

        ran = []
        for row, token in zip(rows, next_tokens):
            row.generated.append(token)
            row.last_token = token
            row.token_times.append(now)
            piece = self.tokenizer.decode([token], skip_special_tokens=True)
            ran.append(
                {
                    "request_id": row.request.request_id,
                    "user_id": row.request.user_id,
                    "phase": "decode",
                    "tokens": 1,
                }
            )
            self._emit(
                "DECODE",
                row.request,
                {"index": len(row.generated), "piece": piece},
                t=now - self._event_base,
                step=self._step,
            )
        self._emit_tick(ran, slots=len(rows), started_at=step_started, finished_at=now)
        self.decode_steps += 1

        finished: list[RequestResult] = []
        keep: list[_Row] = []
        for row in rows:
            eos = self.eos_token_id is not None and row.last_token == self.eos_token_id
            if eos or len(row.generated) >= row.max_tokens:
                reason = "eos" if eos else "max_tokens"
                finished.append(self._finish(row, reason, now))
            else:
                keep.append(row)
        self._rows = keep
        return finished

    def _finish(self, row: _Row, finish_reason: str, finished_at: float) -> RequestResult:
        request = row.request
        generated = row.generated
        ttft_s = row.first_token_at - row.submitted_at
        latency_s = finished_at - row.submitted_at
        tpot_s = (
            (finished_at - row.first_token_at) / (len(generated) - 1)
            if len(generated) > 1
            else None
        )
        text = self.tokenizer.decode(generated, skip_special_tokens=True)

        if self.pool is not None:
            table = self.pool.tables.get(request.request_id)
            freed_ids = list(table.blocks) if table is not None else []
            freed = self.pool.free(request.request_id)
            if freed > 0:
                self._emit(
                    "KV_FREE",
                    request,
                    {
                        "blocks": freed,
                        "remaining": 0,
                        "used": self.pool.used_blocks,
                        "total": self.pool.total_blocks,
                        "freed_ids": freed_ids,
                    },
                    t=finished_at - self._event_base,
                )

        peak_allocated = int(torch.cuda.max_memory_allocated(self.device)) if self._cuda else 0
        peak_reserved = int(torch.cuda.max_memory_reserved(self.device)) if self._cuda else 0
        self._emit(
            "FINISH",
            request,
            {
                "finish_reason": finish_reason,
                "prompt_tokens": row.prompt_tokens,
                "output_tokens": len(generated),
                "ttft_s": round(ttft_s, 6),
                "tpot_s": None if tpot_s is None else round(tpot_s, 6),
                "latency_s": round(latency_s, 6),
                "peak_allocated_mb": round(mib(peak_allocated), 1),
                "peak_reserved_mb": round(mib(peak_reserved), 1),
                "text": text,
            },
            t=finished_at - self._event_base,
        )
        return RequestResult(
            request=request,
            submitted_at=row.submitted_at,
            first_token_at=row.first_token_at,
            finished_at=finished_at,
            prompt_tokens=row.prompt_tokens,
            output_tokens=len(generated),
            token_times=list(row.token_times),
            finish_reason=finish_reason,
            text=text,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
        )

    def kv_stats(self) -> dict:
        bytes_per_tok = self.kv_bytes_per_token
        peak_real_mb = mib(self.peak_real_tokens * bytes_per_tok)
        peak_res_mb = mib(self.peak_reserved_tokens * bytes_per_tok)
        peak_waste_mb = mib(self.peak_waste_tokens * bytes_per_tok)
        waste_ratio = (
            self.peak_waste_tokens / self.peak_reserved_tokens
            if self.peak_reserved_tokens
            else 0.0
        )
        stats = {
            "mode": self.mode,
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "total_steps": self.prefill_steps + self.decode_steps,
            "max_batch": self.max_batch,
            "copy_ops": self.copy_ops,
            "peak_real_tokens": self.peak_real_tokens,
            "peak_reserved_tokens": self.peak_reserved_tokens,
            "peak_waste_tokens": self.peak_waste_tokens,
            "peak_real_kv_mb": round(peak_real_mb, 1),
            "peak_reserved_kv_mb": round(peak_res_mb, 1),
            "peak_waste_kv_mb": round(peak_waste_mb, 1),
            "kv_waste_ratio": waste_ratio,
        }
        if self.pool is not None:
            pstats = self.pool.stats()
            stats.update(
                {
                    "block_size": pstats["block_size"],
                    "total_blocks": pstats["total_blocks"],
                    "peak_used_blocks": pstats["peak_used_blocks"],
                    "pool_mb": round(mib(pstats["pool_bytes"]), 1),
                    "alloc_events": pstats["alloc_events"],
                    "free_events": pstats["free_events"],
                }
            )
        else:
            stats.update(
                {
                    "block_size": None,
                    "total_blocks": None,
                    "peak_used_blocks": None,
                    "pool_mb": None,
                    "alloc_events": 0,
                    "free_events": 0,
                }
            )
        return stats
