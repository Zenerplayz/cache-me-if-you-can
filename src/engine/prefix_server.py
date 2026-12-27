import gc
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.config import EngineConfig
from engine.events import EventLog
from engine.kv import kv_bytes_per_token, mib
from engine.kv_pool import BlockPool
from engine.prefix_cache import RadixPrefixCache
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


class PrefixServer:
    """Act 6 server: paged KV pool without (none) vs with (radix) prefix cache.

    none:  every request prefills its entire prompt and frees all its blocks on finish.
    radix: ``RadixPrefixCache`` indexes full ``block_size`` prompt blocks by
           cumulative token hash; matching prefixes share physical blocks by
           reference count and only prefill the uncached suffix. Finished prefix
           blocks stay cached in LRU order until evicted.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        mode: str = "radix",
        block_size: int = 16,
        total_blocks: int = 320,
        emitter: EventLog | None = None,
        model=None,
        tokenizer=None,
    ):
        if mode not in ("none", "radix"):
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
        self.prefix_cache = (
            RadixPrefixCache(self.pool) if self.mode == "radix" else None
        )

        self._event_base = (
            emitter.start_time if emitter is not None else time.perf_counter()
        )
        self._rows: list[_Row] = []
        self._step = 0
        self.prefill_steps = 0
        self.decode_steps = 0
        self.total_prompt_tokens = 0
        self.prefilled_tokens = 0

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
        shared = self.prefix_cache.shared_count if self.prefix_cache else 0
        cached = self.prefix_cache.cached_count if self.prefix_cache else 0
        payload = {
            "step": self._step,
            "ran": ran,
            "step_ms": round((finished_at - started_at) * 1000.0, 3),
            "slots": slots,
            "kv": {
                "used": self.pool.used_blocks,
                "total": self.pool.total_blocks,
                "shared": shared,
                "cached": cached,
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

    def _ensure_free_blocks(self, needed: int, request: Request) -> bool:
        if self.pool.free_count >= needed:
            return True
        if self.prefix_cache is not None and self.prefix_cache.cached_count > 0:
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
        return self.pool.free_count >= needed

    # ---------- main loop ----------

    def run(self, requests: list[Request], on_result=None) -> None:
        if self._cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        pending = sorted(requests, key=lambda r: r.arrival_s)
        self._rows = []
        self._step = 0
        self.prefill_steps = 0
        self.decode_steps = 0
        self.total_prompt_tokens = 0
        self.prefilled_tokens = 0

        while True:
            if pending and pending[0].arrival_s <= self._clock():
                req = pending[0]
                encoded = self.tokenizer(req.prompt, return_tensors="pt")
                prompt_ids = [int(x) for x in encoded.input_ids[0].tolist()]
                prompt_tokens = len(prompt_ids)
                matched_blocks: list[int] = []
                matched_tokens = 0
                if self.prefix_cache is not None:
                    matched_blocks, matched_tokens = self.prefix_cache.match_prefix(prompt_ids)
                needed_new = max(
                    0, self.pool.blocks_needed(prompt_tokens) - len(matched_blocks)
                )
                if not self._ensure_free_blocks(needed_new, req):
                    # Release matched refcounts if we have to wait a tick.
                    if self.prefix_cache is not None and matched_blocks:
                        self.prefix_cache.release(matched_blocks)
                    if not self._rows:
                        raise RuntimeError(
                            f"Request {req.request_id} ({prompt_tokens} tok) exceeds KV pool"
                        )
                    for done in self._decode_tick():
                        self._deliver(done, on_result)
                    continue
                pending.pop(0)
                row, finished = self._prefill(
                    req, encoded.input_ids, prompt_ids, matched_blocks, matched_tokens
                )
                if finished is not None:
                    self._deliver(finished, on_result)
                elif row is not None:
                    self._rows.append(row)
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

    # ---------- prefill & decode ----------

    def _prefill(
        self,
        request: Request,
        input_ids: torch.Tensor,
        prompt_ids: list[int],
        matched_blocks: list[int],
        matched_tokens: int,
    ) -> tuple[_Row | None, RequestResult | None]:
        max_tokens = min(request.max_tokens, self.config.max_new_tokens)
        submitted_at = time.perf_counter()
        prompt_tokens = len(prompt_ids)
        self.total_prompt_tokens += prompt_tokens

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
        if self.prefix_cache is not None:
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

        suffix_ids = input_ids[:, matched_tokens:].to(self.device)
        suffix_tokens = int(suffix_ids.shape[1])
        self.prefilled_tokens += suffix_tokens

        step_started = time.perf_counter()
        with torch.inference_mode():
            prefix_cache = (
                self.pool.read_request_cache(request.request_id, seq_len=matched_tokens)
                if matched_tokens > 0
                else None
            )
            outputs = self.model(
                input_ids=suffix_ids,
                cache=prefix_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            # Write only the newly computed suffix blocks into the pool.
            bs = self.pool.block_size
            for layer_idx, layer in enumerate(outputs.cache.layers):
                k = layer.keys[0]
                v = layer.values[0]
                for logical_idx in range(len(matched_blocks), len(table.blocks)):
                    phys_block = table.blocks[logical_idx]
                    start = logical_idx * bs
                    end = min(start + bs, prompt_tokens)
                    width = end - start
                    self.pool.k_pool[layer_idx, phys_block, :, :width, :] = k[:, start:end, :]
                    self.pool.v_pool[layer_idx, phys_block, :, :width, :] = v[:, start:end, :]
            next_token = int(outputs.logits[0, -1, :].argmax())
            if self._cuda:
                torch.cuda.synchronize(self.device)
            del outputs, prefix_cache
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
                    "tokens": suffix_tokens,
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
                table = self.pool.tables[rid]
                if table.num_tokens >= table.capacity:
                    self._ensure_free_blocks(1, row.request)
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

        table = self.pool.tables.pop(request.request_id, None)
        if table is not None:
            if self.prefix_cache is not None:
                freed_ids = self.prefix_cache.release(table.blocks)
            else:
                freed_ids = list(table.blocks)
                self.pool.return_blocks(freed_ids)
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
        pstats = self.pool.stats()
        cstats = (
            self.prefix_cache.stats()
            if self.prefix_cache is not None
            else {
                "hits": 0,
                "misses": 0,
                "hit_rate": 0.0,
                "matched_blocks": 0,
                "matched_tokens": 0,
                "cached_blocks": 0,
                "shared_blocks": 0,
                "evictions": 0,
            }
        )
        saved_ratio = (
            1.0 - (self.prefilled_tokens / self.total_prompt_tokens)
            if self.total_prompt_tokens
            else 0.0
        )
        return {
            "mode": self.mode,
            "block_size": self.block_size,
            "total_blocks": self.total_blocks,
            "peak_used_blocks": pstats["peak_used_blocks"],
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "total_prompt_tokens": self.total_prompt_tokens,
            "prefilled_tokens": self.prefilled_tokens,
            "prefill_saved_ratio": saved_ratio,
            **cstats,
        }
