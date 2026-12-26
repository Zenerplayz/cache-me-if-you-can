import gc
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


class BatchingServer:
    """Act 2 scheduler: static batching (before) vs continuous batching (after).

    Both policies share the same prefill (one request per forward, one tick) and the
    same batched decode step (all rows of the running batch in one forward pass over
    a left-padded KV cache).

    static:     collect up to ``batch_size`` waiting requests (closing when full or
                ``window_s`` after the first arrival), prefill them, then decode the
                batch in lockstep until its slowest member finishes. Finished rows
                stop computing but their slots stay idle until the batch closes, and
                arrivals wait for the next batch.
    continuous: admit each arrival when it is due, decode every active request in
                one batched forward each tick, add new rows after their prefill and
                drop finished rows immediately. No idle gap between batches.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        policy: str = "continuous",
        batch_size: int = 4,
        window_s: float = 0.4,
        emitter: EventLog | None = None,
        model=None,
        tokenizer=None,
    ):
        if policy not in ("static", "continuous"):
            raise ValueError(f"Unknown policy: {policy}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if window_s < 0:
            raise ValueError(f"window_s must be >= 0, got {window_s}")
        self.config = config or EngineConfig()
        self.policy = policy
        self.batch_size = batch_size
        self.window_s = float(window_s)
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
        self._cache = None
        self._padded_len = 0
        self._step = 0
        self.admitted_ids: list[str] = []

        self._slot_capacity: int | None = None
        self._batch_index = 0
        self._batch_open_t = 0.0
        self._batch_request_ids: list[str] = []
        self._batch_decode_steps = 0
        self._batch_slot_steps = 0
        self._batch_active_slot_steps = 0

        self.prefill_steps = 0
        self.decode_steps = 0
        self.slot_steps = 0
        self.active_slot_steps = 0
        self.max_batch = 0
        self.batches: list[dict] = []

    # ---------- helpers ----------

    def attach_emitter(self, emitter: EventLog) -> None:
        self.emitter = emitter
        self._event_base = emitter.start_time

    def _clock(self) -> float:
        return time.perf_counter() - self._event_base

    def _sleep_until(self, arrival_s: float) -> None:
        target = self._event_base + arrival_s
        sleep_for = target - time.perf_counter()
        if sleep_for > 0:
            time.sleep(sleep_for)

    def _emit(self, type_: str, request: Request | None, data: dict, t: float, step: int | None = None) -> None:
        if self.emitter is None:
            return
        self.emitter.event(
            type_,
            request.request_id if request is not None else None,
            request.user_id if request is not None else None,
            data,
            t=t,
            step=step,
        )

    def _vram_tick(self) -> dict | None:
        if not self._cuda:
            return None
        return {
            "allocated": int(torch.cuda.memory_allocated(self.device)),
            "reserved": int(torch.cuda.memory_reserved(self.device)),
            "total": self._total_vram_bytes,
        }

    def _emit_tick(
        self, ran: list[dict], slots: int, step_started: float, now: float
    ) -> None:
        if self.emitter is None:
            return
        payload = {
            "step": self._step,
            "ran": ran,
            "step_ms": round((now - step_started) * 1000.0, 3),
            "slots": slots,
        }
        vram = self._vram_tick()
        if vram is not None:
            payload["vram"] = vram
        self.emitter.tick(payload, t=now - self._event_base)

    # ---------- warmup ----------

    def warmup(self) -> None:
        encoded = self.tokenizer("Hello", return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=1,
            )
            _ = int(torch.argmax(outputs.logits[:, -1, :], dim=-1).item())
            if self._cuda:
                torch.cuda.synchronize(self.device)
        del outputs
        gc.collect()
        if self._cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

    # ---------- run loop ----------

    def run(self, requests, on_result=None) -> None:
        pending = sorted(requests, key=lambda r: r.arrival_s)
        self._rows = []
        self._cache = None
        self._padded_len = 0
        self._step = 0
        self.admitted_ids = []
        self._slot_capacity = None
        self._batch_index = 0
        self.batches = []
        self.prefill_steps = 0
        self.decode_steps = 0
        self.slot_steps = 0
        self.active_slot_steps = 0
        self.max_batch = 0

        while True:
            if self.policy == "continuous":
                if pending and pending[0].arrival_s <= self._clock():
                    row, finished = self._prefill(pending.pop(0))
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
                for finished in self._decode_tick():
                    self._deliver(finished, on_result)
            else:
                if not self._rows:
                    if not pending:
                        break
                    if pending[0].arrival_s > self._clock():
                        self._sleep_until(pending[0].arrival_s)
                        continue
                    batch = self._collect_static_batch(pending)
                    self._open_static_batch(batch, on_result)
                    continue
                for finished in self._decode_tick():
                    self._deliver(finished, on_result)
                if not self._rows:
                    self._close_static_batch()

    @staticmethod
    def _deliver(result: RequestResult, on_result) -> None:
        if on_result is not None:
            on_result(result)

    # ---------- static batch collection ----------

    def _collect_static_batch(self, pending: list[Request]) -> list[Request]:
        batch = [pending.pop(0)]
        deadline = batch[0].arrival_s + self.window_s
        while len(batch) < self.batch_size and pending:
            nxt = pending[0]
            if nxt.arrival_s > deadline:
                break
            self._sleep_until(nxt.arrival_s)
            batch.append(pending.pop(0))
        return batch

    def _open_static_batch(self, batch: list[Request], on_result) -> None:
        self._batch_index += 1
        self._slot_capacity = len(batch)
        self._batch_open_t = self._clock()
        self._batch_request_ids = [request.request_id for request in batch]
        self._batch_decode_steps = 0
        self._batch_slot_steps = 0
        self._batch_active_slot_steps = 0
        self.max_batch = max(self.max_batch, len(batch))
        for request in batch:
            row, finished = self._prefill(request)
            if finished is not None:
                self._deliver(finished, on_result)
            elif row is not None:
                self._append_row(row)
        if not self._rows:
            self._close_static_batch()

    def _close_static_batch(self) -> None:
        self.batches.append(
            {
                "batch": self._batch_index,
                "slots": self._slot_capacity or 0,
                "requests": list(self._batch_request_ids),
                "open_s": round(self._batch_open_t, 3),
                "close_s": round(self._clock(), 3),
                "decode_steps": self._batch_decode_steps,
                "slot_steps": self._batch_slot_steps,
                "active_slot_steps": self._batch_active_slot_steps,
            }
        )
        self._slot_capacity = None

    # ---------- prefill ----------

    def _prefill(self, request: Request) -> tuple[_Row | None, RequestResult | None]:
        max_tokens = min(request.max_tokens, self.config.max_new_tokens)
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        submitted_at = time.perf_counter()
        self._emit(
            "ADMIT", request, {"max_tokens": max_tokens}, t=submitted_at - self._event_base
        )
        self.admitted_ids.append(request.request_id)
        encoded = self.tokenizer(request.prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        prompt_tokens = int(input_ids.shape[1])
        self._emit(
            "PREFILL",
            request,
            {"prompt_tokens": prompt_tokens},
            t=time.perf_counter() - self._event_base,
        )
        step_started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                cache=None,
                use_cache=True,
                logits_to_keep=1,
            )
            next_token = int(torch.argmax(outputs.logits[:, -1, :], dim=-1).item())
            if self._cuda:
                torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        cache = outputs.cache
        del outputs
        piece = self.tokenizer.decode([next_token], skip_special_tokens=True)
        self._step += 1
        self._emit(
            "FIRST_TOKEN",
            request,
            {"index": 1, "piece": piece},
            t=now - self._event_base,
            step=self._step,
        )
        slots = self._slot_capacity if self.policy == "static" else 1
        self._emit_tick(
            [
                {
                    "request_id": request.request_id,
                    "user_id": request.user_id,
                    "phase": "prefill",
                    "tokens": prompt_tokens,
                }
            ],
            slots or 1,
            step_started,
            now,
        )
        self.prefill_steps += 1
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

        slots = self._slot_capacity if self.policy == "static" else len(rows)
        slots = slots or len(rows)
        ran = []
        for row, token in zip(rows, next_tokens):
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
        self._emit_tick(ran, slots, step_started, now)
        self.decode_steps += 1
        self.slot_steps += slots
        self.active_slot_steps += len(rows)
        if self.policy == "static":
            self._batch_decode_steps += 1
            self._batch_slot_steps += slots
            self._batch_active_slot_steps += len(rows)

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

    # ---------- completion ----------

    def _finish(self, row: _Row, finish_reason: str, finished_at: float) -> RequestResult:
        request = row.request
        generated = row.generated
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        ttft_s = row.first_token_at - row.submitted_at
        tpot_s = None
        if len(row.token_times) > 1:
            tpot_s = (row.token_times[-1] - row.token_times[0]) / (
                len(row.token_times) - 1
            )
        latency_s = finished_at - row.submitted_at
        if self._cuda:
            peak_allocated = int(torch.cuda.max_memory_allocated(self.device))
            peak_reserved = int(torch.cuda.max_memory_reserved(self.device))
        else:
            peak_allocated = peak_reserved = 0
        row.cache = None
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
        slot_utilization = (
            self.active_slot_steps / self.slot_steps if self.slot_steps else None
        )
        mean_decode_batch = (
            self.active_slot_steps / self.decode_steps if self.decode_steps else None
        )
        return {
            "policy": self.policy,
            "batch_size": self.batch_size,
            "window_s": self.window_s,
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "total_steps": self.prefill_steps + self.decode_steps,
            "decode_tokens": self.active_slot_steps,
            "slot_steps": self.slot_steps,
            "idle_slot_steps": self.slot_steps - self.active_slot_steps,
            "slot_utilization": slot_utilization,
            "mean_decode_batch": mean_decode_batch,
            "max_batch": self.max_batch,
            "batches": list(self.batches),
        }
