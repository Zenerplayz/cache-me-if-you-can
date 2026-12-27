import gc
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
    prompt_ids: list[int]
    prompt_tokens: int
    last_token: int
    generated: list[int]
    token_times: list[float]
    first_token_at: float

    @property
    def true_len(self) -> int:
        return self.prompt_tokens + max(0, len(self.generated) - 1)


@dataclass
class _Preempted:
    row: _Row
    needed_tokens: int
    mode: str
    blocks_released: int
    k_cpu: torch.Tensor | None = None
    v_cpu: torch.Tensor | None = None


class PreemptServer:
    """Act 5 server: paged KV pool with victim preemption (recompute vs CPU swap).

    Both modes share the exact same ``BlockPool``, continuous decode loop, and
    victim-selection policy (largest active row other than the requester). When
    ``free_blocks`` cannot satisfy a new arrival or a lazy block growth, a victim
    is paused rather than crashing or dropping the request:

    recompute: free the victim's GPU blocks immediately; when space returns,
               re-prefill ``prompt_ids + generated[:-1]`` to rebuild KV and resume.
    swap:      copy the victim's blocks to CPU RAM and free GPU blocks; when space
               returns, copy them back to GPU, delete the CPU copy, and resume.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        mode: str = "swap",
        block_size: int = 16,
        total_blocks: int = 128,
        emitter: EventLog | None = None,
        model=None,
        tokenizer=None,
    ):
        if mode not in ("recompute", "swap"):
            raise ValueError(f"Unknown mode: {mode}")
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
        self._preempted: list[_Preempted] = []
        self._step = 0

        self.prefill_steps = 0
        self.decode_steps = 0
        self.preemptions = 0
        self.swapped_blocks = 0
        self.swap_bytes = 0
        self.swap_out_ms = 0.0
        self.swap_in_ms = 0.0
        self.recomputed_tokens = 0
        self.recompute_ms = 0.0
        self.resumes = 0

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
            if self._cuda:
                torch.cuda.synchronize(self.device)
        del cache, outputs
        gc.collect()
        if self._cuda:
            torch.cuda.empty_cache()

    # ---------- preemption & resume ----------

    def _preempt_one(self, reason: str, exclude_id: str | None = None) -> bool:
        candidates = [r for r in self._rows if r.request.request_id != exclude_id]
        if not candidates:
            return False
        # Pick the victim holding the most tokens (frees maximum blocks with fewest pauses).
        victim = max(candidates, key=lambda r: (r.true_len, r.submitted_at))
        self._rows.remove(victim)
        rid = victim.request.request_id
        num_tokens = victim.true_len

        if self.mode == "swap":
            t0 = time.perf_counter()
            freed_ids = list(self.pool.tables[rid].blocks)
            k_cpu, v_cpu, num_tokens, freed = self.pool.swap_out(rid)
            if self._cuda:
                torch.cuda.synchronize(self.device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.swap_out_ms += dt_ms
            self.swapped_blocks += freed
            self.swap_bytes += freed * self.pool.bytes_per_block
            self._preempted.append(
                _Preempted(
                    row=victim,
                    needed_tokens=num_tokens,
                    mode="swapped",
                    blocks_released=freed,
                    k_cpu=k_cpu,
                    v_cpu=v_cpu,
                )
            )
            self.preemptions += 1
            now_t = self._clock()
            self._emit(
                "PREEMPT",
                victim.request,
                {"mode": "swapped", "blocks": freed, "reason": reason},
                t=now_t,
            )
            self._emit(
                "SWAP_OUT",
                victim.request,
                {"blocks": freed, "ms": round(dt_ms, 2)},
                t=now_t,
            )
            self._emit(
                "KV_FREE",
                victim.request,
                {
                    "blocks": freed,
                    "remaining": 0,
                    "used": self.pool.used_blocks,
                    "total": self.pool.total_blocks,
                    "freed_ids": freed_ids,
                },
                t=now_t,
            )
        else:
            freed_ids = list(self.pool.tables[rid].blocks)
            freed = self.pool.free(rid)
            self._preempted.append(
                _Preempted(
                    row=victim,
                    needed_tokens=num_tokens,
                    mode="recompute",
                    blocks_released=freed,
                )
            )
            self.preemptions += 1
            now_t = self._clock()
            self._emit(
                "PREEMPT",
                victim.request,
                {"mode": "recompute", "blocks": freed, "reason": reason},
                t=now_t,
            )
            self._emit(
                "KV_FREE",
                victim.request,
                {
                    "blocks": freed,
                    "remaining": 0,
                    "used": self.pool.used_blocks,
                    "total": self.pool.total_blocks,
                    "freed_ids": freed_ids,
                },
                t=now_t,
            )
        return True

    def _try_resume(self) -> bool:
        if not self._preempted:
            return False
        head = self._preempted[0]
        if not self.pool.can_allocate(head.needed_tokens):
            return False
        self._preempted.pop(0)
        row = head.row
        rid = row.request.request_id

        if head.mode == "swapped":
            t0 = time.perf_counter()
            table, new_blocks = self.pool.swap_in(
                rid, head.k_cpu, head.v_cpu, head.needed_tokens
            )
            if self._cuda:
                torch.cuda.synchronize(self.device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            # Delete CPU copy immediately after transferring back to GPU.
            head.k_cpu = None
            head.v_cpu = None
            self.swap_in_ms += dt_ms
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
            self._emit(
                "SWAP_IN",
                row.request,
                {"blocks": new_blocks, "ms": round(dt_ms, 2)},
                t=now_t,
            )
            self._emit("RESUME", row.request, {"mode": "swapped"}, t=now_t)
        else:
            # Re-prefill exact token history: prompt_ids + generated[:-1].
            full_ids = row.prompt_ids + row.generated[:-1]
            table, new_blocks = self.pool.allocate(rid, len(full_ids))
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
            self._emit(
                "RECOMPUTE",
                row.request,
                {"tokens": len(full_ids), "blocks": new_blocks},
                t=now_t,
            )
            t0 = time.perf_counter()
            ids_t = torch.tensor([full_ids], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                outputs = self.model(input_ids=ids_t, use_cache=True, logits_to_keep=1)
                self.pool.write_prefill(rid, outputs.cache)
                if self._cuda:
                    torch.cuda.synchronize(self.device)
                del outputs
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.recomputed_tokens += len(full_ids)
            self.recompute_ms += dt_ms
            self.resumes += 1
            self._step += 1
            self.prefill_steps += 1
            self._emit_tick(
                [
                    {
                        "request_id": rid,
                        "user_id": row.request.user_id,
                        "phase": "prefill",
                        "tokens": len(full_ids),
                    }
                ],
                slots=1,
                started_at=t0,
                finished_at=t0 + dt_ms / 1000.0,
            )
            self._emit("RESUME", row.request, {"mode": "recompute"}, t=self._clock())

        self._rows.append(row)
        return True

    # ---------- main loop ----------

    def run(self, requests: list[Request], on_result=None) -> None:
        if self._cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        pending = sorted(requests, key=lambda r: r.arrival_s)
        self._rows = []
        self._preempted = []
        self._step = 0
        self.prefill_steps = 0
        self.decode_steps = 0
        self.preemptions = 0
        self.swapped_blocks = 0
        self.swap_bytes = 0
        self.swap_out_ms = 0.0
        self.swap_in_ms = 0.0
        self.recomputed_tokens = 0
        self.recompute_ms = 0.0
        self.resumes = 0

        while True:
            # First resume any preempted request that fits comfortably.
            while self._try_resume():
                pass

            if pending and pending[0].arrival_s <= self._clock():
                req = pending[0]
                est_tokens = len(
                    self.tokenizer(req.prompt, return_tensors="pt").input_ids[0]
                )
                if est_tokens > self.pool.total_blocks * self.pool.block_size:
                    raise RuntimeError(
                        f"Request {req.request_id} ({est_tokens} tok) exceeds entire KV pool"
                    )
                # If pool is full, preempt the largest active victim to admit the arrival.
                while not self.pool.can_allocate(est_tokens):
                    if not self._preempt_one(
                        reason=f"make room for {req.request_id} ({est_tokens} tok)"
                    ):
                        break
                if self.pool.can_allocate(est_tokens):
                    pending.pop(0)
                    row, finished = self._prefill(req)
                    if finished is not None:
                        self._deliver(finished, on_result)
                    elif row is not None:
                        self._rows.append(row)
                    continue

            if not self._rows and not pending and not self._preempted:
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
        self._emit(
            "ADMIT",
            request,
            {"max_tokens": max_tokens},
            t=submitted_at - self._event_base,
        )
        encoded = self.tokenizer(request.prompt, return_tensors="pt")
        input_ids = encoded.input_ids.to(self.device)
        prompt_ids = [int(x) for x in encoded.input_ids[0].tolist()]
        prompt_tokens = len(prompt_ids)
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
            prompt_ids=prompt_ids,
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
        decoded: list[tuple[_Row, int]] = []

        with torch.inference_mode():
            for row in rows:
                if row not in self._rows:
                    # This row was preempted earlier in this same tick.
                    continue
                rid = row.request.request_id
                table = self.pool.tables[rid]
                if table.num_tokens >= table.capacity and self.pool.free_count == 0:
                    if not self._preempt_one(
                        reason=f"KV pool full during decode of {rid}", exclude_id=rid
                    ):
                        raise RuntimeError("KV pool exhausted with single active row")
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
                decoded.append((row, token))
            if self._cuda:
                torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self._step += 1

        for row, token in decoded:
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
        self._emit_tick(ran, slots=len(ran), started_at=step_started, finished_at=now)
        self.decode_steps += 1

        finished: list[RequestResult] = []
        keep: list[_Row] = []
        for row in self._rows:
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
        pstats = self.pool.stats()
        return {
            "mode": self.mode,
            "block_size": self.block_size,
            "total_blocks": self.total_blocks,
            "peak_used_blocks": pstats["peak_used_blocks"],
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "preemptions": self.preemptions,
            "resumes": self.resumes,
            "swapped_blocks": self.swapped_blocks,
            "swap_mb": round(mib(self.swap_bytes), 2),
            "swap_out_ms": round(self.swap_out_ms, 2),
            "swap_in_ms": round(self.swap_in_ms, 2),
            "recomputed_tokens": self.recomputed_tokens,
            "recompute_ms": round(self.recompute_ms, 2),
        }
