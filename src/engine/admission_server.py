import gc
import math
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import kv_bytes_per_token, mib
from engine.kv_pool import BlockPool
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

    @property
    def true_len(self) -> int:
        return self.prompt_tokens + max(0, len(self.generated) - 1)


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p
    low = int(math.floor(rank))
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


class AdmissionServer:
    """Act 7 server: open FIFO overload (before) vs guarded admission & fairness (after).

    open:    unbounded FIFO queue, ignores client cancellations (runs zombie
             requests to max_tokens), and admits blindly without per-user caps.
    guarded: bounded queue (``max_queue_depth``) + per-user queue cap
             (``max_per_user_queue``) + KV budget check -> fast ``REJECT`` on
             overload; immediate ``CANCEL`` cleanup freeing KV blocks; fair
             least-served scheduling from the queue.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        mode: str = "guarded",
        block_size: int = 16,
        total_blocks: int = 256,
        max_active: int = 3,
        max_queue_depth: int = 4,
        max_per_user_queue: int = 2,
        emitter: EventLog | None = None,
        model=None,
        tokenizer=None,
    ):
        if mode not in ("open", "guarded"):
            raise ValueError(f"Unknown mode: {mode}")
        self.config = config or EngineConfig()
        self.mode = mode
        self.block_size = block_size
        self.total_blocks = total_blocks
        self.max_active = max_active
        self.max_queue_depth = max_queue_depth
        self.max_per_user_queue = max_per_user_queue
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
        self._queue: list[Request] = []
        self._user_served: dict[str, int] = {}
        self._step = 0

        self.prefill_steps = 0
        self.decode_steps = 0
        self.admitted_count = 0
        self.completed_count = 0
        self.rejected_count = 0
        self.cancelled_count = 0
        self.peak_queue_depth = 0
        self.queue_waits_s: list[float] = []
        self.non_storm_waits_s: list[float] = []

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
                "shared": 0,
                "cached": 0,
            },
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
            if self._cuda:
                torch.cuda.synchronize(self.device)
        del cache, outputs
        gc.collect()
        if self._cuda:
            torch.cuda.empty_cache()

    # ---------- admission & fair scheduling ----------

    def _enqueue_arrival(self, req: Request) -> None:
        if self.mode == "open":
            self._queue.append(req)
            self.peak_queue_depth = max(self.peak_queue_depth, len(self._queue))
            return

        # Guarded mode: check KV budget, per-user queue cap, and total queue cap.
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

    def _pop_next_from_queue(self) -> Request | None:
        if not self._queue:
            return None
        if self.mode == "open":
            return self._queue.pop(0)
        # Guarded mode: fair least-served-user scheduling (ties broken by arrival).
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

    def run(self, requests: list[Request], on_result=None) -> None:
        if self._cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        pending = sorted(requests, key=lambda r: r.arrival_s)
        self._rows = []
        self._queue = []
        self._user_served = {}
        self._step = 0
        self.prefill_steps = 0
        self.decode_steps = 0
        self.admitted_count = 0
        self.completed_count = 0
        self.rejected_count = 0
        self.cancelled_count = 0
        self.peak_queue_depth = 0
        self.queue_waits_s = []
        self.non_storm_waits_s = []

        while True:
            while pending and pending[0].arrival_s <= self._clock():
                self._enqueue_arrival(pending.pop(0))

            if self._queue and len(self._rows) < self.max_active:
                candidate = self._pop_next_from_queue()
                if candidate is not None:
                    est_tokens = len(
                        self.tokenizer(candidate.prompt, return_tensors="pt").input_ids[0]
                    )
                    if self.pool.can_allocate(est_tokens):
                        row, finished = self._prefill(candidate)
                        if finished is not None:
                            self._deliver(finished, on_result)
                        elif row is not None:
                            self._rows.append(row)
                        continue
                    else:
                        # Put back at front if pool momentarily tight.
                        self._queue.insert(0, candidate)

            if not self._rows and not self._queue and not pending:
                break
            if not self._rows:
                if pending:
                    self._sleep_until(pending[0].arrival_s)
                continue
            for done in self._decode_tick():
                self._deliver(done, on_result)

    @staticmethod
    def _deliver(result: RequestResult, on_result) -> None:
        if on_result is not None:
            on_result(result)

    # ---------- prefill & decode ----------

    def _prefill(self, request: Request) -> tuple[_Row | None, RequestResult | None]:
        max_tokens = min(request.max_tokens, self.config.max_new_tokens)
        submitted_at = time.perf_counter()
        self.admitted_count += 1
        self._user_served[request.user_id] = self._user_served.get(request.user_id, 0) + 1
        wait_s = max(0.0, (submitted_at - self._event_base) - request.arrival_s)
        self.queue_waits_s.append(wait_s)
        if request.user_id != "U12":
            self.non_storm_waits_s.append(wait_s)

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
            self.pool.write_prefill(request.request_id, outputs.cache)
            next_token = int(outputs.logits[0, -1, :].argmax())
            if self._cuda:
                torch.cuda.synchronize(self.device)
            del outputs
        now = time.perf_counter()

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
        )
        if max_tokens <= 1 or (
            self.eos_token_id is not None and next_token == self.eos_token_id
        ):
            reason = "eos" if next_token == self.eos_token_id else "max_tokens"
            return None, self._finish(row, reason, now)
        return row, None

    def _decode_tick(self) -> list[RequestResult]:
        rows = list(self._rows)
        step_started = time.perf_counter()
        ran = []
        next_tokens: list[int] = []

        with torch.inference_mode():
            for row in rows:
                rid = row.request.request_id
                req_cache = self.pool.read_request_cache(rid, seq_len=row.true_len)
                token_tensor = torch.tensor([[row.last_token]], device=self.device)
                outputs = self.model(
                    input_ids=token_tensor,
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
            if self._cuda:
                torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self._step += 1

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
            # In guarded mode, honor client disconnect immediately!
            if (
                self.mode == "guarded"
                and row.request.cancel_after_tokens is not None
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

    def _cancel(self, row: _Row, cancelled_at: float) -> RequestResult:
        request = row.request
        self.cancelled_count += 1
        table = self.pool.tables.get(request.request_id)
        freed_ids = list(table.blocks) if table is not None else []
        freed = self.pool.free(request.request_id)
        self._emit(
            "CANCEL",
            request,
            {"freed_blocks": freed, "reason": "client_disconnected"},
            t=cancelled_at - self._event_base,
        )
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

    def stats(self) -> dict:
        mean_wait = (
            sum(self.queue_waits_s) / len(self.queue_waits_s)
            if self.queue_waits_s
            else None
        )
        mean_non_storm_wait = (
            sum(self.non_storm_waits_s) / len(self.non_storm_waits_s)
            if self.non_storm_waits_s
            else None
        )
        return {
            "mode": self.mode,
            "max_active": self.max_active,
            "max_queue_depth": self.max_queue_depth,
            "max_per_user_queue": self.max_per_user_queue,
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "total_steps": self.prefill_steps + self.decode_steps,
            "admitted_count": self.admitted_count,
            "completed_count": self.completed_count,
            "rejected_count": self.rejected_count,
            "cancelled_count": self.cancelled_count,
            "peak_queue_depth": self.peak_queue_depth,
            "mean_queue_wait_s": mean_wait,
            "p95_queue_wait_s": _percentile(self.queue_waits_s, 0.95),
            "non_storm_mean_wait_s": mean_non_storm_wait,
            "peak_used_blocks": self.pool.peak_used_blocks,
        }
