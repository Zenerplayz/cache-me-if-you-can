"""Unified Serving Engine — combines the winning mechanism from every act (2–7):

  - Act 2: Continuous batching (join right after prefill, drop on finish)
  - Act 3: Chunked prefill (interleave 1 decode tick after each chunk)
  - Act 4: Paged BlockPool + fused Triton PagedAttention (CPU fallback when no Triton)
  - Act 5: Preemption via CPU swap (evict unreferenced prefix blocks FIRST, then swap)
  - Act 6: Radix prefix cache (refcounts + LRU eviction)
  - Act 7: Guarded admission (KV budget, per-user cap, queue cap -> fast REJECT),
           immediate CANCEL cleanup, and least-served-user fair scheduling.
"""

import gc
import math
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import kv_bytes_per_token, mib
from engine.kv_pool import BlockPool
from engine.paged_attention_triton import HAS_TRITON, paged_attention_triton
from engine.prefix_cache import RadixPrefixCache
from engine.request import Request, RequestResult

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


@dataclass
class _PrefillState:
    request: Request
    submitted_at: float
    max_tokens: int
    prompt_ids: list[int]
    prompt_tokens: int
    input_ids: torch.Tensor
    matched_blocks: list[int]
    matched_tokens: int
    table_blocks: list[int]
    chunk_size: int
    chunks_total: int
    offset: int
    chunks_done: int = 0
    cache: object = None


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

    @property
    def true_len(self) -> int:
        return self.prompt_tokens + max(0, len(self.generated) - 1)


@dataclass
class _Swapped:
    row: _Row
    needed_tokens: int
    blocks_released: int
    k_cpu: torch.Tensor
    v_cpu: torch.Tensor


class UnifiedServer:
    def __init__(
        self,
        config: EngineConfig | None = None,
        block_size: int = 16,
        total_blocks: int = 320,
        chunk_size: int = 256,
        max_active: int = 6,
        max_queue_depth: int = 6,
        max_per_user_queue: int = 2,
        use_triton: bool = True,
        emitter: EventLog | None = None,
        model=None,
        tokenizer=None,
    ):
        self.config = config or EngineConfig()
        self.block_size = block_size
        self.total_blocks = total_blocks
        self.chunk_size = chunk_size
        self.max_active = max_active
        self.max_queue_depth = max_queue_depth
        self.max_per_user_queue = max_per_user_queue
        self.emitter = emitter

        torch.manual_seed(self.config.seed)
        self.device = torch.device(self.config.device)
        self._cuda = self.device.type == "cuda"
        self.use_triton = bool(use_triton and self._cuda and HAS_TRITON)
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

        cfg = self.model.config
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.pool = BlockPool(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=head_dim,
            total_blocks=total_blocks,
            block_size=block_size,
            dtype=self.dtype,
            device=self.device,
        )
        self.prefix_cache = RadixPrefixCache(self.pool)

        self._event_base = (
            emitter.start_time if emitter is not None else time.perf_counter()
        )
        self._rows: list[_Row] = []
        self._queue: list[Request] = []
        self._swapped: list[_Swapped] = []
        self._active_prefill: _PrefillState | None = None
        self._user_served: dict[str, int] = {}
        self._step = 0

        self.prefill_steps = 0
        self.decode_steps = 0
        self.admitted_count = 0
        self.completed_count = 0
        self.rejected_count = 0
        self.cancelled_count = 0
        self.preemptions = 0
        self.resumes = 0
        self.total_prompt_tokens = 0
        self.prefilled_tokens = 0
        self.peak_queue_depth = 0
        self.max_batch = 0
        self.max_prefill_step_ms = 0.0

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
            "kv": {
                "used": self.pool.used_blocks,
                "total": self.pool.total_blocks,
                "shared": self.prefix_cache.shared_count,
                "cached": self.prefix_cache.cached_count,
            },
            "preemptions": self.preemptions,
        }
        if self._cuda:
            payload["vram"] = self._vram_snapshot()
        self.emitter.tick(payload, t=finished_at - self._event_base)

    def warmup(self, max_new_tokens: int = 4) -> None:
        ids = self.tokenizer("Hello", return_tensors="pt").input_ids.to(self.device)
        with torch.inference_mode():
            outputs = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
            cache = outputs.cache
            next_token = int(outputs.logits[0, -1, :].argmax())
            for _ in range(max(0, max_new_tokens - 1)):
                outputs = self.model(
                    input_ids=torch.tensor([[next_token]], device=self.device),
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = outputs.cache
                next_token = int(outputs.logits[0, -1, :].argmax())
            if self.use_triton:
                cfg = self.model.config
                hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
                q_w = torch.zeros((1, cfg.num_attention_heads, hd), dtype=self.dtype, device=self.device)
                bt_w = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
                sl_w = torch.ones((1,), dtype=torch.int32, device=self.device)
                paged_attention_triton(q_w, self.pool.k_pool[0], self.pool.v_pool[0], bt_w, sl_w)
            if self._cuda:
                torch.cuda.synchronize(self.device)
        del cache, outputs
        gc.collect()
        if self._cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    # ---------- memory reclamation (Act 6 LRU evict FIRST, Act 5 swap SECOND) ----------

    def _evict_prefix_if_needed(self, needed: int, request: Request) -> None:
        if self.pool.free_count >= needed:
            return
        deficit = needed - self.pool.free_count
        evicted_ids = self.prefix_cache.evict(deficit)
        if evicted_ids:
            now_t = self._clock()
            self._emit(
                "PREFIX_EVICT",
                request,
                {"evicted": len(evicted_ids), "freed_ids": evicted_ids},
                t=now_t,
            )
            self._emit(
                "KV_FREE",
                request,
                {
                    "blocks": len(evicted_ids),
                    "used": self.pool.used_blocks,
                    "total": self.pool.total_blocks,
                    "freed_ids": evicted_ids,
                },
                t=now_t,
            )

    def _ensure_free_blocks(
        self, needed: int, request: Request, allow_swap: bool = True
    ) -> bool:
        self._evict_prefix_if_needed(needed, request)
        if self.pool.free_count >= needed:
            return True
        if not allow_swap:
            return False
        while self.pool.free_count < needed:
            candidates = [r for r in self._rows if r.request.request_id != request.request_id]
            if not candidates:
                return False
            victim = max(candidates, key=lambda r: (r.true_len, r.submitted_at))
            self._swap_out_row(victim, reason=f"make room for {request.request_id}")
            self._evict_prefix_if_needed(needed, request)
        return self.pool.free_count >= needed

    def _swap_out_row(self, victim: _Row, reason: str) -> None:
        self._rows.remove(victim)
        rid = victim.request.request_id
        table = self.pool.tables.get(rid)
        if table is None:
            return
        num_tokens = table.num_tokens
        idx = torch.tensor(table.blocks, dtype=torch.long, device=self.device)
        k_cpu = self.pool.k_pool[:, idx].detach().to("cpu", non_blocking=False).contiguous()
        v_cpu = self.pool.v_pool[:, idx].detach().to("cpu", non_blocking=False).contiguous()
        all_blocks = list(table.blocks)
        self.pool.tables.pop(rid, None)
        freed_ids = self.prefix_cache.release(all_blocks)
        self.preemptions += 1
        now_t = self._clock()
        self._swapped.append(
            _Swapped(
                row=victim,
                needed_tokens=num_tokens,
                blocks_released=len(all_blocks),
                k_cpu=k_cpu,
                v_cpu=v_cpu,
            )
        )
        self._emit(
            "PREEMPT",
            victim.request,
            {"mode": "swapped", "blocks": len(all_blocks), "reason": reason},
            t=now_t,
        )
        self._emit("SWAP_OUT", victim.request, {"blocks": len(all_blocks)}, t=now_t)
        if freed_ids:
            self._emit(
                "KV_FREE",
                victim.request,
                {
                    "blocks": len(freed_ids),
                    "remaining": 0,
                    "used": self.pool.used_blocks,
                    "total": self.pool.total_blocks,
                    "freed_ids": freed_ids,
                },
                t=now_t,
            )

    def _try_resume_swapped(self) -> bool:
        if not self._swapped or len(self._rows) >= self.max_active:
            return False
        head = self._swapped[0]
        needed_blocks = self.pool.blocks_needed(head.needed_tokens)
        self._evict_prefix_if_needed(needed_blocks, head.row.request)
        if self.pool.free_count < needed_blocks:
            return False
        self._swapped.pop(0)
        row = head.row
        rid = row.request.request_id
        table, new_blocks = self.pool.swap_in(rid, head.k_cpu, head.v_cpu, head.needed_tokens)
        head.k_cpu = None  # free CPU RAM immediately after transfer
        head.v_cpu = None
        self.resumes += 1
        now_t = self._clock()
        self._emit(
            "KV_ALLOC",
            row.request,
            {
                "blocks": new_blocks,
                "used": self.pool.used_blocks,
                "total": self.pool.total_blocks,
                "block_ids": list(table.blocks),
            },
            t=now_t,
        )
        self._emit("SWAP_IN", row.request, {"blocks": new_blocks}, t=now_t)
        self._emit("RESUME", row.request, {"mode": "swapped"}, t=now_t)
        self._rows.append(row)
        self.max_batch = max(self.max_batch, len(self._rows))
        return True

    # ---------- Act 7 admission & fairness ----------

    def _enqueue_arrival(self, req: Request) -> None:
        est_tokens = len(self.tokenizer(req.prompt, return_tensors="pt").input_ids[0])
        if self.pool.blocks_needed(est_tokens + req.max_tokens) > self.pool.total_blocks:
            self.rejected_count += 1
            self._emit(
                "REJECT",
                req,
                {"reason": "exceeds_kv_budget", "queue_depth": len(self._queue)},
                t=self._clock(),
            )
            return
        user_queued = sum(1 for q in self._queue if q.user_id == req.user_id)
        if user_queued >= self.max_per_user_queue:
            self.rejected_count += 1
            self._emit(
                "REJECT",
                req,
                {"reason": "user_rate_limit", "queue_depth": len(self._queue)},
                t=self._clock(),
            )
            return
        if len(self._queue) >= self.max_queue_depth:
            self.rejected_count += 1
            self._emit(
                "REJECT",
                req,
                {"reason": "queue_full", "queue_depth": len(self._queue)},
                t=self._clock(),
            )
            return
        self._queue.append(req)
        self.peak_queue_depth = max(self.peak_queue_depth, len(self._queue))

    def _pop_fair(self) -> Request:
        best_idx = 0
        best_score = (self._user_served.get(self._queue[0].user_id, 0), self._queue[0].arrival_s)
        for i in range(1, len(self._queue)):
            q = self._queue[i]
            score = (self._user_served.get(q.user_id, 0), q.arrival_s)
            if score < best_score:
                best_score = score
                best_idx = i
        return self._queue.pop(best_idx)

    # ---------- main loop ----------

    def run(
        self,
        requests: list[Request],
        on_result=None,
        live_queue=None,
        stop_event=None,
        reset_event=None,
    ) -> None:
        if self._cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        pending = sorted(requests, key=lambda r: r.arrival_s)
        self._rows = []
        self._queue = []
        self._swapped = []
        self._active_prefill = None
        self._user_served = {}
        self._step = 0
        self.prefill_steps = 0
        self.decode_steps = 0
        self.admitted_count = 0
        self.completed_count = 0
        self.rejected_count = 0
        self.cancelled_count = 0
        self.preemptions = 0
        self.resumes = 0
        self.total_prompt_tokens = 0
        self.prefilled_tokens = 0
        self.peak_queue_depth = 0
        self.max_batch = 0
        self.max_prefill_step_ms = 0.0

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if reset_event is not None and reset_event.is_set():
                from collections import deque

                pending.clear()
                self._rows.clear()
                self._queue.clear()
                self._swapped.clear()
                self._active_prefill = None
                self._user_served.clear()
                self.pool.tables.clear()
                self.pool.free_blocks = deque(range(self.pool.total_blocks))
                self.pool.peak_used_blocks = 0
                self.prefix_cache = RadixPrefixCache(self.pool)
                self._step = 0
                self.prefill_steps = 0
                self.decode_steps = 0
                self.admitted_count = 0
                self.completed_count = 0
                self.rejected_count = 0
                self.cancelled_count = 0
                self.preemptions = 0
                self.resumes = 0
                self.total_prompt_tokens = 0
                self.prefilled_tokens = 0
                self.peak_queue_depth = 0
                self.max_batch = 0
                self.max_prefill_step_ms = 0.0
                reset_event.clear()
                continue
            if live_queue is not None:
                while not live_queue.empty():
                    try:
                        pending.append(live_queue.get_nowait())
                    except Exception:
                        break
                pending.sort(key=lambda r: r.arrival_s)

            while pending and pending[0].arrival_s <= self._clock():
                self._enqueue_arrival(pending.pop(0))

            # Resume any swapped victim before starting new work.
            while self._try_resume_swapped():
                pass

            # Start a new chunked prefill if none is in flight and there is room.
            if (
                self._active_prefill is None
                and self._queue
                and len(self._rows) < self.max_active
            ):
                req = self._pop_fair()
                if not self._start_prefill(req):
                    self._queue.insert(0, req)

            if self._active_prefill is not None:
                row, finished = self._run_prefill_chunk(self._active_prefill)
                if row is not None or finished is not None:
                    self._active_prefill = None
                if finished is not None:
                    self._deliver(finished, on_result)
                elif row is not None:
                    self._rows.append(row)
                    self.max_batch = max(self.max_batch, len(self._rows))
                # Interleave 1 batched decode tick right after this chunk (Act 3).
                if self._rows:
                    for done in self._decode_tick():
                        self._deliver(done, on_result)
                continue

            if not self._rows and not self._queue and not self._swapped and not pending:
                if live_queue is None:
                    break
                time.sleep(0.05)
                continue
            if not self._rows:
                if pending:
                    if live_queue is not None:
                        time.sleep(min(0.05, max(0.0, pending[0].arrival_s - self._clock())))
                    else:
                        self._sleep_until(pending[0].arrival_s)
                elif live_queue is not None:
                    time.sleep(0.05)
                continue
            for done in self._decode_tick():
                self._deliver(done, on_result)

    @staticmethod
    def _deliver(result: RequestResult, on_result) -> None:
        if on_result is not None:
            on_result(result)

    # ---------- chunked prefill + prefix cache ----------

    def _start_prefill(self, request: Request) -> bool:
        encoded = self.tokenizer(request.prompt, return_tensors="pt")
        prompt_ids = [int(x) for x in encoded.input_ids[0].tolist()]
        prompt_tokens = len(prompt_ids)
        matched_blocks, matched_tokens = self.prefix_cache.match_prefix(prompt_ids)
        needed_new = max(0, self.pool.blocks_needed(prompt_tokens) - len(matched_blocks))
        if not self._ensure_free_blocks(needed_new, request, allow_swap=True):
            if matched_blocks:
                self.prefix_cache.release(matched_blocks)
            return False

        submitted_at = time.perf_counter()
        self.admitted_count += 1
        self.total_prompt_tokens += prompt_tokens
        self._user_served[request.user_id] = self._user_served.get(request.user_id, 0) + 1
        max_tokens = min(request.max_tokens, self.config.max_new_tokens)

        self._emit(
            "ADMIT",
            request,
            {"max_tokens": max_tokens},
            t=submitted_at - self._event_base,
        )
        self._emit(
            "PREFILL",
            request,
            {"prompt_tokens": prompt_tokens, "suffix_tokens": prompt_tokens - matched_tokens},
            t=time.perf_counter() - self._event_base,
        )
        if matched_blocks:
            self._emit(
                "PREFIX_HIT",
                request,
                {
                    "matched_blocks": len(matched_blocks),
                    "matched_tokens": matched_tokens,
                    "refcount": self.prefix_cache._by_block[matched_blocks[0]].refcount,
                },
                t=time.perf_counter() - self._event_base,
            )

        table, new_blocks = self.pool.allocate_with_prefix(
            request.request_id, matched_blocks, prompt_tokens
        )
        self.prefix_cache.insert_blocks(
            prompt_ids, table.blocks, start_block_idx=len(matched_blocks)
        )
        if new_blocks:
            self._emit(
                "KV_ALLOC",
                request,
                {
                    "blocks": len(new_blocks),
                    "used": self.pool.used_blocks,
                    "total": self.pool.total_blocks,
                    "block_ids": list(new_blocks),
                },
                t=time.perf_counter() - self._event_base,
            )

        suffix_len = prompt_tokens - matched_tokens
        eff_chunk = min(self.chunk_size, suffix_len)
        chunks_total = max(1, math.ceil(suffix_len / eff_chunk))
        prefix_cache = (
            self.pool.read_request_cache(request.request_id, seq_len=matched_tokens)
            if matched_tokens > 0
            else None
        )
        self._active_prefill = _PrefillState(
            request=request,
            submitted_at=submitted_at,
            max_tokens=max_tokens,
            prompt_ids=prompt_ids,
            prompt_tokens=prompt_tokens,
            input_ids=encoded.input_ids.to(self.device),
            matched_blocks=matched_blocks,
            matched_tokens=matched_tokens,
            table_blocks=list(table.blocks),
            chunk_size=eff_chunk,
            chunks_total=chunks_total,
            offset=matched_tokens,
            cache=prefix_cache,
        )
        return True

    def _run_prefill_chunk(
        self, st: _PrefillState
    ) -> tuple[_Row | None, RequestResult | None]:
        start = st.offset
        end = min(start + st.chunk_size, st.prompt_tokens)
        chunk_ids = st.input_ids[:, start:end]
        chunk_tokens = end - start
        is_last = end >= st.prompt_tokens
        self.prefilled_tokens += chunk_tokens

        step_started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(
                input_ids=chunk_ids,
                cache=st.cache,
                use_cache=True,
                logits_to_keep=1,
            )
            st.cache = outputs.cache
            next_token = int(outputs.logits[0, -1, :].argmax()) if is_last else -1
            if self._cuda:
                torch.cuda.synchronize(self.device)
            del outputs
        now = time.perf_counter()

        st.offset = end
        st.chunks_done += 1
        self._step += 1
        self.prefill_steps += 1
        step_ms = (now - step_started) * 1000.0
        self.max_prefill_step_ms = max(self.max_prefill_step_ms, step_ms)

        if st.chunks_total > 1:
            self._emit(
                "PREFILL_CHUNK",
                st.request,
                {
                    "chunk": st.chunks_done,
                    "chunks_total": st.chunks_total,
                    "chunk_tokens": chunk_tokens,
                    "done_tokens": end,
                    "prompt_tokens": st.prompt_tokens,
                },
                t=now - self._event_base,
                step=self._step,
            )
        self._emit_tick(
            [
                {
                    "request_id": st.request.request_id,
                    "user_id": st.request.user_id,
                    "phase": "prefill",
                    "tokens": chunk_tokens,
                }
            ],
            slots=1,
            started_at=step_started,
            finished_at=now,
        )

        if not is_last:
            return None, None

        # Copy the completed suffix K/V straight into the paged pool.
        bs = self.pool.block_size
        for layer_idx, layer in enumerate(st.cache.layers):
            k = layer.keys[0]
            v = layer.values[0]
            for logical_idx in range(len(st.matched_blocks), len(st.table_blocks)):
                phys_block = st.table_blocks[logical_idx]
                s = logical_idx * bs
                e = min(s + bs, st.prompt_tokens)
                w = e - s
                self.pool.k_pool[layer_idx, phys_block, :, :w, :] = k[:, s:e, :]
                self.pool.v_pool[layer_idx, phys_block, :, :w, :] = v[:, s:e, :]
        st.cache = None

        piece = self.tokenizer.decode([next_token], skip_special_tokens=True)
        self._emit(
            "FIRST_TOKEN",
            st.request,
            {"index": 1, "piece": piece},
            t=now - self._event_base,
            step=self._step,
        )
        row = _Row(
            request=st.request,
            submitted_at=st.submitted_at,
            max_tokens=st.max_tokens,
            prompt_tokens=st.prompt_tokens,
            last_token=next_token,
            generated=[next_token],
            token_times=[now],
            first_token_at=now,
        )
        if st.max_tokens <= 1 or (
            self.eos_token_id is not None and next_token == self.eos_token_id
        ):
            reason = "eos" if next_token == self.eos_token_id else "max_tokens"
            return None, self._finish(row, reason, now)
        return row, None

    # ---------- batched decode (Triton on CUDA, pure PyTorch fallback on CPU) ----------

    def _decode_tick(self) -> list[RequestResult]:
        if self.use_triton:
            return self._decode_tick_triton()
        return self._decode_tick_cpu()

    def _decode_tick_triton(self) -> list[RequestResult]:
        rows = list(self._rows)
        batch_size = len(rows)
        step_started = time.perf_counter()

        phys_blocks: list[int] = []
        slot_idxs: list[int] = []
        positions: list[int] = []
        seq_lens_list: list[int] = []
        for row in rows:
            rid = row.request.request_id
            table = self.pool.tables[rid]
            if table.num_tokens >= table.capacity:
                self._ensure_free_blocks(1, row.request, allow_swap=True)
            pos, new_blocks = self.pool.grow_for_token(rid)
            if new_blocks > 0:
                new_ids = self.pool.tables[rid].blocks[-new_blocks:]
                self._emit(
                    "KV_ALLOC",
                    row.request,
                    {
                        "blocks": new_blocks,
                        "used": self.pool.used_blocks,
                        "total": self.pool.total_blocks,
                        "block_ids": list(new_ids),
                    },
                    t=time.perf_counter() - self._event_base,
                )
            table = self.pool.tables[rid]
            phys_blocks.append(table.blocks[pos // self.pool.block_size])
            slot_idxs.append(pos % self.pool.block_size)
            positions.append(pos)
            seq_lens_list.append(table.num_tokens)

        max_blks = max(len(self.pool.tables[r.request.request_id].blocks) for r in rows)
        bt = torch.zeros((batch_size, max_blks), dtype=torch.int32, device=self.device)
        for b, row in enumerate(rows):
            blks = self.pool.tables[row.request.request_id].blocks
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

        with torch.inference_mode():
            hidden = self.model.model.embed_tokens(input_ids)
            cos, sin = self.model.model.rotary_emb(hidden, position_ids)
            for layer_idx, layer in enumerate(self.model.model.layers):
                residual = hidden
                h = layer.input_layernorm(hidden)
                attn = layer.self_attn
                q = attn.q_proj(h).view(batch_size, 1, num_q_heads, head_dim).transpose(1, 2)
                k = attn.k_proj(h).view(batch_size, 1, num_kv_heads, head_dim).transpose(1, 2)
                v = attn.v_proj(h).view(batch_size, 1, num_kv_heads, head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                self.pool.k_pool[layer_idx, phys_t, :, slot_t, :] = k[:, :, 0, :]
                self.pool.v_pool[layer_idx, phys_t, :, slot_t, :] = v[:, :, 0, :]
                attn_out = paged_attention_triton(
                    q[:, :, 0, :].contiguous(),
                    self.pool.k_pool[layer_idx],
                    self.pool.v_pool[layer_idx],
                    bt,
                    seq_lens,
                    sm_scale=attn.scaling,
                )
                hidden = residual + attn.o_proj(attn_out.reshape(batch_size, 1, -1))
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            logits = self.model.lm_head(self.model.model.norm(hidden))
            next_tokens = [int(t) for t in logits[:, 0, :].argmax(dim=-1)]
            if self._cuda:
                torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        return self._post_decode(rows, next_tokens, step_started, now)

    def _decode_tick_cpu(self) -> list[RequestResult]:
        rows = list(self._rows)
        step_started = time.perf_counter()
        next_tokens: list[int] = []
        with torch.inference_mode():
            for row in rows:
                rid = row.request.request_id
                table = self.pool.tables[rid]
                if table.num_tokens >= table.capacity:
                    self._ensure_free_blocks(1, row.request, allow_swap=True)
                req_cache = self.pool.read_request_cache(rid, seq_len=row.true_len)
                outputs = self.model(
                    input_ids=torch.tensor([[row.last_token]], device=self.device),
                    cache=req_cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                token = int(outputs.logits[0, -1, :].argmax())
                pos, new_blocks = self.pool.grow_for_token(rid)
                self.pool.write_token(rid, pos, outputs.cache)
                del outputs, req_cache
                if new_blocks > 0:
                    new_ids = self.pool.tables[rid].blocks[-new_blocks:]
                    self._emit(
                        "KV_ALLOC",
                        row.request,
                        {
                            "blocks": new_blocks,
                            "used": self.pool.used_blocks,
                            "total": self.pool.total_blocks,
                            "block_ids": list(new_ids),
                        },
                        t=time.perf_counter() - self._event_base,
                    )
                next_tokens.append(token)
        now = time.perf_counter()
        return self._post_decode(rows, next_tokens, step_started, now)

    def _post_decode(
        self,
        rows: list[_Row],
        next_tokens: list[int],
        step_started: float,
        now: float,
    ) -> list[RequestResult]:
        self._step += 1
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
            if (
                row.request.cancel_after_tokens is not None
                and len(row.generated) >= row.request.cancel_after_tokens
            ):
                finished.append(self._cancel(row, now))
                continue
            eos = self.eos_token_id is not None and row.last_token == self.eos_token_id
            if eos or len(row.generated) >= row.max_tokens:
                reason = "eos" if eos else "max_tokens"
                finished.append(self._finish(row, reason, now))
            else:
                keep.append(row)
        self._rows = keep
        return finished

    def _release_request(self, request_id: str) -> list[int]:
        table = self.pool.tables.pop(request_id, None)
        if table is None:
            return []
        return self.prefix_cache.release(table.blocks)

    def _cancel(self, row: _Row, cancelled_at: float) -> RequestResult:
        request = row.request
        self.cancelled_count += 1
        freed_ids = self._release_request(request.request_id)
        self._emit(
            "CANCEL",
            request,
            {"freed_blocks": len(freed_ids), "reason": "client_disconnected"},
            t=cancelled_at - self._event_base,
        )
        if freed_ids:
            self._emit(
                "KV_FREE",
                request,
                {
                    "blocks": len(freed_ids),
                    "remaining": 0,
                    "used": self.pool.used_blocks,
                    "total": self.pool.total_blocks,
                    "freed_ids": freed_ids,
                },
                t=cancelled_at - self._event_base,
            )
        text = self.tokenizer.decode(row.generated, skip_special_tokens=True)
        peak_allocated = int(torch.cuda.max_memory_allocated(self.device)) if self._cuda else 0
        peak_reserved = int(torch.cuda.max_memory_reserved(self.device)) if self._cuda else 0
        return RequestResult(
            request=request,
            submitted_at=row.submitted_at,
            first_token_at=row.first_token_at,
            finished_at=cancelled_at,
            prompt_tokens=row.prompt_tokens,
            output_tokens=len(row.generated),
            token_times=list(row.token_times),
            finish_reason="cancelled",
            text=text,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
        )

    def _finish(self, row: _Row, finish_reason: str, finished_at: float) -> RequestResult:
        request = row.request
        self.completed_count += 1
        generated = row.generated
        ttft_s = row.first_token_at - row.submitted_at
        latency_s = finished_at - row.submitted_at
        tpot_s = (
            (finished_at - row.first_token_at) / (len(generated) - 1)
            if len(generated) > 1
            else None
        )
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        freed_ids = self._release_request(request.request_id)
        if freed_ids:
            self._emit(
                "KV_FREE",
                request,
                {
                    "blocks": len(freed_ids),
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

    def stats(self) -> dict:
        cstats = self.prefix_cache.stats()
        saved_ratio = (
            1.0 - (self.prefilled_tokens / self.total_prompt_tokens)
            if self.total_prompt_tokens
            else 0.0
        )
        return {
            "use_triton": self.use_triton,
            "block_size": self.block_size,
            "total_blocks": self.total_blocks,
            "chunk_size": self.chunk_size,
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "total_steps": self.prefill_steps + self.decode_steps,
            "admitted_count": self.admitted_count,
            "completed_count": self.completed_count,
            "cancelled_count": self.cancelled_count,
            "rejected_count": self.rejected_count,
            "preemptions": self.preemptions,
            "resumes": self.resumes,
            "total_prompt_tokens": self.total_prompt_tokens,
            "prefilled_tokens": self.prefilled_tokens,
            "prefill_saved_ratio": saved_ratio,
            "peak_queue_depth": self.peak_queue_depth,
            "max_batch": self.max_batch,
            "max_prefill_step_ms": round(self.max_prefill_step_ms, 2),
            "peak_used_blocks": self.pool.peak_used_blocks,
            **cstats,
        }
