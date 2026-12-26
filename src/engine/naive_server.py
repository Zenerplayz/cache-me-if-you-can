import gc
import time
from dataclasses import asdict, dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
_MIB = 2**20


def is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


@dataclass
class CrashReport:
    request_id: str
    user_id: str
    phase: str
    t: float
    error: str
    prompt_tokens: int
    kv_bytes_per_token: int
    prompt_kv_mb: float
    allocated_mb: float
    reserved_mb: float
    limit_mb: float
    total_mb: float
    free_mb: float
    weights_mb: float
    held_requests: int
    held_tokens: int
    held_kv_mb: float
    vram_fraction: float | None
    abandoned_requests: list[str] = field(default_factory=list)
    freed_requests: list[str] = field(default_factory=list)
    freed_tokens: int = 0
    probes: list[dict] = field(default_factory=list)
    recovery: dict = field(default_factory=dict)


@dataclass
class _Active:
    request: Request
    submitted_at: float
    max_tokens: int
    prompt_tokens: int
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    last_token: int
    generated: list[int]
    token_times: list[float]
    first_token_at: float
    cache: object = None

    def held_tokens(self) -> int:
        return self.prompt_tokens + max(0, len(self.generated) - 1)


class NaiveAcceptAllServer:
    """Act 1 naive accept-all server.

    Admits every arrival immediately, prefills it, and holds its KV cache until the
    request finishes. Decode is FIFO: one token per tick for the oldest active
    request. No admission control, no KV accounting, no eviction, no recovery path:
    when the CUDA allocator raises OutOfMemoryError mid-request, the server dies.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        emitter: EventLog | None = None,
        vram_fraction: float | None = None,
    ):
        self.config = config or EngineConfig()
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
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)
        if self.config.dtype not in _DTYPES:
            raise ValueError(f"Unsupported dtype: {self.config.dtype}")
        self.vram_fraction = None
        if self._cuda and vram_fraction is not None:
            fraction = float(vram_fraction)
            if not 0.0 < fraction <= 1.0:
                raise ValueError(f"vram_fraction must be in (0, 1], got {vram_fraction}")
            torch.cuda.set_per_process_memory_fraction(
                fraction, self.device.index if self.device.index is not None else torch.cuda.current_device()
            )
            self.vram_fraction = fraction
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_id, dtype=_DTYPES[self.config.dtype]
        ).to(self.device)
        self.model.eval()
        self.eos_token_id = self.tokenizer.eos_token_id
        self.kv_bytes_per_token = kv_bytes_per_token(
            self.model.config, element_bytes=_DTYPE_BYTES[self.config.dtype]
        )
        self.weights_bytes = (
            int(torch.cuda.memory_allocated(self.device)) if self._cuda else 0
        )
        self._event_base = emitter.start_time if emitter is not None else time.perf_counter()
        self._active: list[_Active] = []
        self._step = 0
        self.admitted_ids: list[str] = []
        self.crashed = False
        self.crash: CrashReport | None = None
        self.peak_allocated_bytes = 0
        self.peak_reserved_bytes = 0

    # ---------- helpers ----------

    def attach_emitter(self, emitter: EventLog) -> None:
        self.emitter = emitter
        self._event_base = emitter.start_time

    @property
    def limit_bytes(self) -> int:
        if not self._cuda:
            return 0
        if self.vram_fraction is not None:
            return int(self._total_vram_bytes * self.vram_fraction)
        return self._total_vram_bytes

    def _mem(self) -> dict:
        if not self._cuda:
            return {"allocated": 0, "reserved": 0, "free": 0}
        allocated = int(torch.cuda.memory_allocated(self.device))
        reserved = int(torch.cuda.memory_reserved(self.device))
        free, _total = torch.cuda.mem_get_info(self.device)
        return {"allocated": allocated, "reserved": reserved, "free": int(free)}

    def _mem_mb(self) -> dict:
        m = self._mem()
        return {
            "allocated_mb": round(mib(m["allocated"]), 1),
            "reserved_mb": round(mib(m["reserved"]), 1),
            "free_mb": round(mib(m["free"]), 1),
        }

    def _vram_tick(self) -> dict | None:
        if not self._cuda:
            return None
        m = self._mem()
        payload = {
            "allocated": m["allocated"],
            "reserved": m["reserved"],
            "total": self._total_vram_bytes,
        }
        if self.vram_fraction is not None:
            payload["limit"] = self.limit_bytes
        return payload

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

    def _emit_tick(
        self,
        request: Request,
        phase: str,
        tokens: int,
        step_started: float,
        now: float,
        extra: dict | None = None,
    ) -> None:
        if self.emitter is None:
            return
        payload = {
            "step": self._step,
            "ran": [
                {
                    "request_id": request.request_id,
                    "user_id": request.user_id,
                    "phase": phase,
                    "tokens": tokens,
                }
            ],
            "step_ms": round((now - step_started) * 1000.0, 3),
        }
        vram = self._vram_tick()
        if vram is not None:
            payload["vram"] = vram
        if extra:
            payload.update(extra)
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

    def run(self, requests, on_result=None) -> CrashReport | None:
        pending = sorted(requests, key=lambda r: r.arrival_s)
        self._active = []
        self._step = 0
        self.admitted_ids = []
        self.crashed = False
        self.crash = None
        while True:
            if self.crashed:
                break
            elapsed = time.perf_counter() - self._event_base
            if pending and pending[0].arrival_s <= elapsed:
                request = pending.pop(0)
                active_req, finished = self._admit_and_prefill(request)
                if self.crashed:
                    break
                if finished is not None:
                    self._deliver(finished, on_result)
                elif active_req is not None:
                    self._active.append(active_req)
                continue
            if not self._active and not pending:
                break
            if not self._active:
                target = self._event_base + pending[0].arrival_s
                sleep_for = target - time.perf_counter()
                if sleep_for > 0:
                    time.sleep(sleep_for)
                continue
            finished = self._decode_step(self._active[0])
            if self.crashed:
                break
            if finished is not None:
                self._active.pop(0)
                self._deliver(finished, on_result)
        return self.crash

    @staticmethod
    def _deliver(result: RequestResult, on_result) -> None:
        if on_result is not None:
            on_result(result)

    # ---------- admission + prefill ----------

    def _admit_and_prefill(self, request: Request) -> tuple[_Active | None, RequestResult | None]:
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

        oom_error = None
        at_oom: dict | None = None
        step_started = time.perf_counter()
        outputs = None
        next_token = 0
        try:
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
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            oom_error = _one_line(str(exc))
            at_oom = self._mem()
            outputs = None

        if oom_error is not None:
            gc.collect()
            self._handle_oom(
                oom_error,
                at_oom or self._mem(),
                request,
                "prefill",
                prompt_tokens,
                active_request=None,
            )
            return None, None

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
        self._emit_tick(request, "prefill", prompt_tokens, step_started, now)

        if self._cuda:
            self.peak_allocated_bytes = max(
                self.peak_allocated_bytes, int(torch.cuda.max_memory_allocated(self.device))
            )
            self.peak_reserved_bytes = max(
                self.peak_reserved_bytes, int(torch.cuda.max_memory_reserved(self.device))
            )

        active_req = _Active(
            request=request,
            submitted_at=submitted_at,
            max_tokens=max_tokens,
            prompt_tokens=prompt_tokens,
            input_ids=input_ids,
            attention_mask=attention_mask,
            last_token=next_token,
            generated=[next_token],
            token_times=[now],
            first_token_at=now,
            cache=cache,
        )
        active_req.attention_mask = self._extend_mask(attention_mask)
        if max_tokens <= 1 or (self.eos_token_id is not None and next_token == self.eos_token_id):
            reason = "eos" if next_token == self.eos_token_id else "max_tokens"
            return None, self._finish(active_req, reason, now)
        return active_req, None

    def _extend_mask(self, mask: torch.Tensor) -> torch.Tensor:
        ones = torch.ones((1, 1), device=self.device, dtype=mask.dtype)
        return torch.cat([mask, ones], dim=1)

    # ---------- decode ----------

    def _decode_step(self, act: _Active) -> RequestResult | None:
        step_started = time.perf_counter()
        next_input = torch.tensor([[act.last_token]], device=self.device, dtype=torch.long)

        oom_error = None
        at_oom: dict | None = None
        outputs = None
        next_token = 0
        try:
            with torch.inference_mode():
                outputs = self.model(
                    input_ids=next_input,
                    attention_mask=act.attention_mask,
                    cache=act.cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                next_token = int(torch.argmax(outputs.logits[:, -1, :], dim=-1).item())
                if self._cuda:
                    torch.cuda.synchronize(self.device)
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            oom_error = _one_line(str(exc))
            at_oom = self._mem()
            outputs = None

        if oom_error is not None:
            gc.collect()
            self._handle_oom(
                oom_error,
                at_oom or self._mem(),
                act.request,
                "decode",
                act.prompt_tokens,
                active_request=act,
            )
            return None

        now = time.perf_counter()
        act.cache = outputs.cache
        del outputs
        act.last_token = next_token
        act.generated.append(next_token)
        act.token_times.append(now)
        index = len(act.generated)

        piece = self.tokenizer.decode([next_token], skip_special_tokens=True)
        self._step += 1
        self._emit(
            "DECODE",
            act.request,
            {"index": index, "piece": piece},
            t=now - self._event_base,
            step=self._step,
        )
        self._emit_tick(act.request, "decode", 1, step_started, now)

        if self._cuda:
            self.peak_allocated_bytes = max(
                self.peak_allocated_bytes, int(torch.cuda.max_memory_allocated(self.device))
            )
            self.peak_reserved_bytes = max(
                self.peak_reserved_bytes, int(torch.cuda.max_memory_reserved(self.device))
            )

        if self.eos_token_id is not None and next_token == self.eos_token_id:
            return self._finish(act, "eos", now)
        if len(act.generated) >= act.max_tokens:
            return self._finish(act, "max_tokens", now)
        act.attention_mask = self._extend_mask(act.attention_mask)
        return None

    # ---------- completion ----------

    def _finish(self, act: _Active, finish_reason: str, finished_at: float) -> RequestResult:
        request = act.request
        generated = act.generated
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        ttft_s = act.first_token_at - act.submitted_at
        tpot_s = None
        if len(act.token_times) > 1:
            tpot_s = (act.token_times[-1] - act.token_times[0]) / (len(act.token_times) - 1)
        latency_s = finished_at - act.submitted_at
        if self._cuda:
            peak_allocated = int(torch.cuda.max_memory_allocated(self.device))
            peak_reserved = int(torch.cuda.max_memory_reserved(self.device))
        else:
            peak_allocated = peak_reserved = 0

        act.cache = None
        del act.input_ids
        del act.attention_mask

        self._emit(
            "FINISH",
            request,
            {
                "finish_reason": finish_reason,
                "prompt_tokens": act.prompt_tokens,
                "output_tokens": len(generated),
                "ttft_s": round(ttft_s, 6),
                "tpot_s": None if tpot_s is None else round(tpot_s, 6),
                "latency_s": round(latency_s, 6),
                "peak_allocated_mb": round(peak_allocated / _MIB, 1),
                "peak_reserved_mb": round(peak_reserved / _MIB, 1),
                "text": text,
            },
            t=finished_at - self._event_base,
        )
        return RequestResult(
            request=request,
            submitted_at=act.submitted_at,
            first_token_at=act.first_token_at,
            finished_at=finished_at,
            prompt_tokens=act.prompt_tokens,
            output_tokens=len(generated),
            token_times=list(act.token_times),
            finish_reason=finish_reason,
            text=text,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
        )

    # ---------- OOM: diagnostics, probes, recovery ----------

    def _handle_oom(
        self,
        error_text: str,
        at_oom: dict,
        request: Request,
        phase: str,
        prompt_tokens: int,
        active_request: _Active | None,
    ) -> None:
        t_oom = time.perf_counter() - self._event_base
        self.crashed = True
        others = [a for a in self._active if a is not active_request]
        held_tokens = sum(a.held_tokens() for a in others)
        held_kv_mb = mib(held_tokens * self.kv_bytes_per_token)
        prompt_kv_mb = mib(prompt_tokens * self.kv_bytes_per_token)
        freed_requests = [a.request.request_id for a in self._active]
        freed_tokens = sum(a.held_tokens() for a in self._active)
        freed_kv_mb = mib(freed_tokens * self.kv_bytes_per_token)

        crash = CrashReport(
            request_id=request.request_id,
            user_id=request.user_id,
            phase=phase,
            t=round(t_oom, 6),
            error=error_text,
            prompt_tokens=prompt_tokens,
            kv_bytes_per_token=self.kv_bytes_per_token,
            prompt_kv_mb=round(prompt_kv_mb, 1),
            allocated_mb=round(mib(at_oom["allocated"]), 1),
            reserved_mb=round(mib(at_oom["reserved"]), 1),
            limit_mb=round(mib(self.limit_bytes), 1),
            total_mb=round(mib(self._total_vram_bytes), 1),
            free_mb=round(mib(at_oom["free"]), 1),
            weights_mb=round(mib(self.weights_bytes), 1),
            held_requests=len(others),
            held_tokens=held_tokens,
            held_kv_mb=round(held_kv_mb, 1),
            vram_fraction=self.vram_fraction,
            abandoned_requests=[a.request.request_id for a in others],
            freed_requests=freed_requests,
            freed_tokens=freed_tokens,
        )
        self.crash = crash

        self._emit(
            "OOM",
            request,
            {
                "phase": phase,
                "error": error_text,
                "prompt_tokens": prompt_tokens,
                "kv_bytes_per_token": self.kv_bytes_per_token,
                "prompt_kv_mb": round(prompt_kv_mb, 1),
                **self._mem_mb_from(at_oom),
                "limit_mb": crash.limit_mb,
                "total_mb": crash.total_mb,
                "weights_mb": crash.weights_mb,
                "held_requests": crash.held_requests,
                "held_tokens": held_tokens,
                "held_kv_mb": crash.held_kv_mb,
                "freed_requests": len(freed_requests),
                "freed_tokens": freed_tokens,
                "freed_kv_mb": round(freed_kv_mb, 1),
                "vram_fraction": self.vram_fraction,
            },
            t=t_oom,
        )

        # Probe 1: is the CUDA context still usable while the remaining caches are held?
        crash.probes.append(
            self._probe("small_forward_while_caches_held", "small_forward")
        )
        # Probe 2: does retrying the failed prefill still OOM while the caches are held?
        crash.probes.append(
            self._probe("retry_prefill_while_caches_held", "prefill", request.prompt)
        )

        # Release everything the dead server was holding (as a restart would).
        for act in self._active:
            act.cache = None
        self._active.clear()
        gc.collect()
        if self._cuda:
            torch.cuda.empty_cache()
        rel = self._mem_mb()
        crash.probes.append(
            {
                "name": "release_held_caches",
                "ok": True,
                "detail": (
                    f"dropped {len(freed_requests)} KV cache(s) ({freed_tokens} tok, "
                    f"{freed_kv_mb:.1f} MiB) + torch.cuda.empty_cache(); "
                    f"alloc {rel['allocated_mb']:.1f} MiB, reserved {rel['reserved_mb']:.1f} MiB"
                ),
                "t": round(time.perf_counter() - self._event_base, 6),
                **rel,
            }
        )
        # Probe 3: small forward after release.
        crash.probes.append(self._probe("small_forward_after_release", "small_forward"))
        # Probe 4: the same prefill after release (this is what a restart would redo).
        crash.probes.append(
            self._probe("retry_prefill_after_release", "prefill", request.prompt)
        )
        for probe in crash.probes:
            self._emit_probe(probe)

        context_ok = bool(crash.probes and crash.probes[0]["ok"])
        recovery = {
            "context_ok": context_ok,
            "engine_state_lost": True,
            "naive_server_action": "crash",
            "restart_required": True,
            "freed_requests": freed_requests,
            "freed_tokens": freed_tokens,
            "freed_kv_mb": round(freed_kv_mb, 1),
            "message": (
                "CUDA context is still healthy, but the naive server has no recovery path: "
                "the in-flight request's state is lost and the remaining KV caches had to be "
                "dropped before any GPU work could fit again. Restart required."
                if context_ok
                else "CUDA context did not survive the OOM; process restart required."
            ),
        }
        crash.recovery = recovery
        self._emit("RECOVERY", None, recovery, t=time.perf_counter() - self._event_base)

    @staticmethod
    def _mem_mb_from(mem: dict) -> dict:
        return {
            "allocated_mb": round(mib(mem["allocated"]), 1),
            "reserved_mb": round(mib(mem["reserved"]), 1),
            "free_mb": round(mib(mem["free"]), 1),
        }

    def _emit_probe(self, probe: dict) -> None:
        if self.emitter is None:
            return
        self.emitter.event("CUDA_PROBE", None, None, probe, t=probe["t"])

    def _probe(self, name: str, kind: str, prompt: str | None = None) -> dict:
        started = time.perf_counter()
        ok = True
        detail = ""
        outputs = None
        input_ids = None
        attention_mask = None
        try:
            if kind == "small_forward":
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
                detail = (
                    f"tiny forward succeeded in {(time.perf_counter() - started) * 1000:.1f} ms; "
                    "CUDA context alive"
                )
            else:
                encoded = self.tokenizer(prompt, return_tensors="pt")
                input_ids = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)
                prompt_tokens = int(input_ids.shape[1])
                with torch.inference_mode():
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        cache=None,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    _ = int(torch.argmax(outputs.logits[:, -1, :], dim=-1).item())
                    if self._cuda:
                        torch.cuda.synchronize(self.device)
                elapsed = time.perf_counter() - started
                detail = f"{prompt_tokens}-token prefill succeeded in {elapsed:.2f} s"
        except Exception as exc:
            ok = False
            elapsed = time.perf_counter() - started
            head = "OOM again" if is_oom_error(exc) else f"{type(exc).__name__}"
            detail = f"{head} after {elapsed:.2f} s: {_one_line(str(exc))}"
            outputs = None
        mem = self._mem_mb()
        try:
            del outputs
            del input_ids
            del attention_mask
            gc.collect()
            if self._cuda:
                torch.cuda.empty_cache()
        except Exception:
            pass
        return {
            "name": name,
            "ok": ok,
            "detail": detail,
            "t": round(time.perf_counter() - self._event_base, 6),
            **mem,
        }

    def crash_summary(self) -> dict:
        if self.crash is None:
            return {}
        data = asdict(self.crash)
        probes = data.pop("probes", [])
        recovery = data.pop("recovery", {})
        return {"oom": data, "probes": probes, "recovery": recovery}
