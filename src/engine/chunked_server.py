import gc
import math
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.batch_cache import append_row, build_decode_inputs, drop_rows, seq_length
from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import kv_bytes_per_token, mib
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
    input_ids: torch.Tensor
    prompt_tokens: int
    chunk_size: int
    chunks_total: int
    offset: int = 0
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
    cache: object = None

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


class ChunkedPrefillServer:
    """Act 3 scheduler: full prefill (before) vs chunked prefill (after).

    Both modes share continuous batched decode (from Act 2). The only change is
    whether a newly arrived prompt is prefilled in one exclusive forward pass or
    split into ``chunk_size``-token chunks interleaved with decode ticks:

    chunk_size=None:  prefill the entire prompt before any active decode runs.
    chunk_size=K:     run one K-token prefill chunk, then immediately run one
                      batched decode tick over all active rows before the next chunk.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        chunk_size: int | None = 256,
        emitter: EventLog | None = None,
        model=None,
        tokenizer=None,
    ):
        if chunk_size is not None and chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1 or None, got {chunk_size}")
        self.config = config or EngineConfig()
        self.chunk_size = chunk_size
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
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else AutoTokenizer.from_pretrained(self.config.model_id)
        )
        self.model = (
            model
            if model is not None
            else AutoModelForCausalLM.from_pretrained(
                self.config.model_id, dtype=_DTYPES[self.config.dtype]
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
        self._event_base = (
            emitter.start_time if emitter is not None else time.perf_counter()
        )
        self._rows: list[_Row] = []
        self._prefill_queue: list[_PrefillState] = []
        self._cache = None
        self._padded_len = 0
        self._step = 0
        self.admitted_ids: list[str] = []

        self.prefill_steps = 0
        self.prefill_chunks = 0
        self.decode_steps = 0
        self.active_slot_steps = 0
        self.max_batch = 0
        self.max_prefill_step_ms = 0.0
        self.max_decode_step_ms = 0.0
        self._all_itl_s: list[float] = []
        self._decode_user_itl_s: dict[str, list[float]] = {}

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

    # ---------- main loop ----------

    def run(self, requests: list[Request], on_result=None) -> None:
        if self._cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        pending = sorted(requests, key=lambda r: r.arrival_s)
        self._rows = []
        self._prefill_queue = []
        self._cache = None
        self._padded_len = 0
        self._step = 0
        self.admitted_ids = []
        self.prefill_steps = 0
        self.prefill_chunks = 0
        self.decode_steps = 0
        self.active_slot_steps = 0
        self.max_batch = 0
        self.max_prefill_step_ms = 0.0
        self.max_decode_step_ms = 0.0
        self._all_itl_s = []
        self._decode_user_itl_s = {}

        while True:
            # Admit any arrivals whose arrival time has passed.
            while pending and pending[0].arrival_s <= self._clock():
                state = self._admit(pending.pop(0), on_result)
                if state is not None:
                    self._prefill_queue.append(state)

            if not self._prefill_queue and not self._rows and not pending:
                break

            if not self._prefill_queue and not self._rows:
                self._sleep_until(pending[0].arrival_s)
                continue

            if self._prefill_queue:
                if self.chunk_size is None:
                    # Full unchunked prefill: monopolize until the prompt finishes.
                    row, finished = self._run_prefill_chunk(self._prefill_queue[0])
                    if row is not None or finished is not None:
                        self._prefill_queue.pop(0)
                    if finished is not None:
                        self._deliver(finished, on_result)
                    elif row is not None:
                        self._append_row(row)
                    # Keep checking arrivals / prefills before decoding (Act 2 behavior).
                    continue
                else:
                    # Chunked prefill: run exactly ONE chunk, then let active decodes advance.
                    row, finished = self._run_prefill_chunk(self._prefill_queue[0])
                    if row is not None or finished is not None:
                        self._prefill_queue.pop(0)
                    if finished is not None:
                        self._deliver(finished, on_result)
                    elif row is not None:
                        self._append_row(row)
                    if self._rows:
                        for done in self._decode_tick():
                            self._deliver(done, on_result)
                    continue

            # No prefills queued: run one batched decode tick.
            for done in self._decode_tick():
                self._deliver(done, on_result)

    @staticmethod
    def _deliver(result: RequestResult, on_result) -> None:
        if on_result is not None:
            on_result(result)

    # ---------- admission & prefill ----------

    def _admit(self, request: Request, on_result) -> _PrefillState | None:
        max_tokens = min(request.max_tokens, self.config.max_new_tokens)
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        submitted_at = time.perf_counter()
        self.admitted_ids.append(request.request_id)
        self._emit(
            "ADMIT",
            request,
            {"max_tokens": max_tokens},
            t=submitted_at - self._event_base,
        )
        encoded = self.tokenizer(request.prompt, return_tensors="pt")
        input_ids = encoded.input_ids.to(self.device)
        prompt_tokens = int(input_ids.shape[1])
        self._emit(
            "PREFILL",
            request,
            {"prompt_tokens": prompt_tokens},
            t=time.perf_counter() - self._event_base,
        )
        eff_chunk = (
            prompt_tokens if self.chunk_size is None else min(self.chunk_size, prompt_tokens)
        )
        chunks_total = max(1, math.ceil(prompt_tokens / eff_chunk))
        return _PrefillState(
            request=request,
            submitted_at=submitted_at,
            max_tokens=max_tokens,
            input_ids=input_ids,
            prompt_tokens=prompt_tokens,
            chunk_size=eff_chunk,
            chunks_total=chunks_total,
        )

    def _run_prefill_chunk(
        self, state: _PrefillState
    ) -> tuple[_Row | None, RequestResult | None]:
        start = state.offset
        end = min(start + state.chunk_size, state.prompt_tokens)
        chunk_ids = state.input_ids[:, start:end]
        chunk_tokens = end - start
        is_last = end >= state.prompt_tokens

        step_started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(
                input_ids=chunk_ids,
                cache=state.cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = outputs.cache
            next_token = int(outputs.logits[0, -1, :].argmax()) if is_last else -1
            if self._cuda:
                torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        del outputs

        state.cache = cache
        state.offset = end
        state.chunks_done += 1
        self._step += 1
        step_ms = (now - step_started) * 1000.0
        self.prefill_steps += 1
        self.prefill_chunks += 1
        self.max_prefill_step_ms = max(self.max_prefill_step_ms, step_ms)

        if state.chunks_total > 1:
            self._emit(
                "PREFILL_CHUNK",
                state.request,
                {
                    "chunk": state.chunks_done,
                    "chunks_total": state.chunks_total,
                    "chunk_tokens": chunk_tokens,
                    "done_tokens": end,
                    "prompt_tokens": state.prompt_tokens,
                },
                t=now - self._event_base,
                step=self._step,
            )

        self._emit_tick(
            [
                {
                    "request_id": state.request.request_id,
                    "user_id": state.request.user_id,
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

        piece = self.tokenizer.decode([next_token], skip_special_tokens=True)
        self._emit(
            "FIRST_TOKEN",
            state.request,
            {"index": 1, "piece": piece},
            t=now - self._event_base,
            step=self._step,
        )
        row = _Row(
            request=state.request,
            submitted_at=state.submitted_at,
            max_tokens=state.max_tokens,
            prompt_tokens=state.prompt_tokens,
            last_token=next_token,
            generated=[next_token],
            token_times=[now],
            first_token_at=now,
            cache=cache,
        )
        state.cache = None
        if state.max_tokens <= 1 or (
            self.eos_token_id is not None and next_token == self.eos_token_id
        ):
            reason = "eos" if next_token == self.eos_token_id else "max_tokens"
            return None, self._finish(row, reason, now)
        return row, None

    # ---------- batched decode ----------

    def _append_row(self, row: _Row) -> None:
        if self._cache is None:
            self._cache = row.cache
            self._padded_len = seq_length(self._cache)
        else:
            self._cache, self._padded_len = append_row(
                self._cache, self._padded_len, row.cache
            )
        row.cache = None
        self._rows.append(row)
        self.max_batch = max(self.max_batch, len(self._rows))

    def _decode_tick(self) -> list[RequestResult]:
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

        step_ms = (now - step_started) * 1000.0
        self.max_decode_step_ms = max(self.max_decode_step_ms, step_ms)
        ran = []
        for row, token in zip(rows, next_tokens):
            gap = now - row.token_times[-1]
            self._all_itl_s.append(gap)
            self._decode_user_itl_s.setdefault(row.request.request_id, []).append(gap)
            row.generated.append(token)
            row.last_token = token
            row.token_times.append(now)
            index = len(row.generated)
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
                {"index": index, "piece": piece},
                t=now - self._event_base,
                step=self._step,
            )
        self._emit_tick(ran, slots=len(rows), started_at=step_started, finished_at=now)
        self.decode_steps += 1
        self.active_slot_steps += len(rows)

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
            self._rows = [rows[i] for i in keep]
        else:
            self._cache = None
            self._padded_len = 0
            self._rows = []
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

    # ---------- summary ----------

    def scheduler_stats(self) -> dict:
        mean_itl = (
            sum(self._all_itl_s) / len(self._all_itl_s) if self._all_itl_s else None
        )
        mean_decode_batch = (
            self.active_slot_steps / self.decode_steps if self.decode_steps else None
        )
        return {
            "mode": "full" if self.chunk_size is None else "chunked",
            "chunk_size": self.chunk_size,
            "prefill_steps": self.prefill_steps,
            "prefill_chunks": self.prefill_chunks,
            "decode_steps": self.decode_steps,
            "total_steps": self.prefill_steps + self.decode_steps,
            "decode_tokens": self.active_slot_steps,
            "mean_decode_batch": mean_decode_batch,
            "max_batch": self.max_batch,
            "max_prefill_step_ms": round(self.max_prefill_step_ms, 2),
            "max_decode_step_ms": round(self.max_decode_step_ms, 2),
            "mean_itl_s": mean_itl,
            "p50_itl_s": _percentile(self._all_itl_s, 0.50),
            "p95_itl_s": _percentile(self._all_itl_s, 0.95),
            "p99_itl_s": _percentile(self._all_itl_s, 0.99),
            "max_itl_s": max(self._all_itl_s) if self._all_itl_s else None,
        }
