import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.config import EngineConfig
from engine.events import EventLog
from engine.request import Request, RequestResult

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class ModelRunner:
    """Act 0 naive runner: one request at a time, greedy decoding, manual KV loop."""

    def __init__(self, config: EngineConfig | None = None, emitter: EventLog | None = None):
        self.config = config or EngineConfig()
        self.emitter = emitter
        torch.manual_seed(self.config.seed)
        self.device = torch.device(self.config.device)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.seed)
            self._total_vram_bytes = int(
                torch.cuda.get_device_properties(self.device).total_memory
            )
        else:
            self._total_vram_bytes = 0
        self._step = 0

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)
        if self.config.dtype not in _DTYPES:
            raise ValueError(f"Unsupported dtype: {self.config.dtype}")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_id, dtype=_DTYPES[self.config.dtype]
        ).to(self.device)
        self.model.eval()
        self.eos_token_id = self.tokenizer.eos_token_id

    def generate(self, request: Request, submitted_at: float | None = None) -> RequestResult:
        if submitted_at is None:
            submitted_at = time.perf_counter()
        max_new_tokens = min(request.max_tokens, self.config.max_new_tokens)
        if max_new_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_new_tokens}")
        emitter = self.emitter
        event_base = emitter.start_time if emitter is not None else 0.0

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        encoded = self.tokenizer(request.prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        prompt_tokens = int(input_ids.shape[1])
        if emitter is not None:
            emitter.event(
                "PREFILL",
                request.request_id,
                request.user_id,
                {"prompt_tokens": prompt_tokens},
            )

        generated: list[int] = []
        token_times: list[float] = []
        first_token_at = submitted_at
        finish_reason = "max_tokens"

        with torch.inference_mode():
            past = None
            next_input = input_ids
            next_mask = attention_mask
            for step in range(max_new_tokens):
                step_started = time.perf_counter()
                outputs = self.model(
                    input_ids=next_input,
                    attention_mask=next_mask,
                    cache=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past = outputs.cache
                next_token = int(torch.argmax(outputs.logits[:, -1, :], dim=-1).item())
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                now = time.perf_counter()
                if step == 0:
                    first_token_at = now
                token_times.append(now)
                generated.append(next_token)

                if emitter is not None:
                    self._step += 1
                    event_t = now - event_base
                    piece = self.tokenizer.decode([next_token], skip_special_tokens=True)
                    if step == 0:
                        emitter.event(
                            "FIRST_TOKEN",
                            request.request_id,
                            request.user_id,
                            {"index": 1, "piece": piece},
                            t=event_t,
                            step=self._step,
                        )
                    else:
                        emitter.event(
                            "DECODE",
                            request.request_id,
                            request.user_id,
                            {"index": step + 1, "piece": piece},
                            t=event_t,
                            step=self._step,
                        )
                    tick_payload = {
                        "step": self._step,
                        "ran": [
                            {
                                "request_id": request.request_id,
                                "user_id": request.user_id,
                                "phase": "prefill" if step == 0 else "decode",
                                "tokens": prompt_tokens if step == 0 else 1,
                            }
                        ],
                        "step_ms": round((now - step_started) * 1000.0, 3),
                    }
                    if self.device.type == "cuda":
                        tick_payload["vram"] = {
                            "allocated": int(torch.cuda.memory_allocated(self.device)),
                            "reserved": int(torch.cuda.memory_reserved(self.device)),
                            "total": int(self._total_vram_bytes),
                        }
                    emitter.tick(tick_payload, t=event_t)

                if self.eos_token_id is not None and next_token == self.eos_token_id:
                    finish_reason = "eos"
                    break
                next_input = torch.tensor(
                    [[next_token]], device=self.device, dtype=torch.long
                )
                next_mask = torch.cat(
                    [
                        next_mask,
                        torch.ones((1, 1), device=self.device, dtype=next_mask.dtype),
                    ],
                    dim=1,
                )
            finished_at = time.perf_counter()
            del past

        if self.device.type == "cuda":
            peak_allocated = int(torch.cuda.max_memory_allocated(self.device))
            peak_reserved = int(torch.cuda.max_memory_reserved(self.device))
        else:
            peak_allocated = peak_reserved = 0

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        ttft_s = first_token_at - submitted_at
        tpot_s = None
        if len(token_times) > 1:
            tpot_s = (token_times[-1] - first_token_at) / (len(token_times) - 1)
        latency_s = finished_at - submitted_at

        if emitter is not None:
            emitter.event(
                "FINISH",
                request.request_id,
                request.user_id,
                {
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": len(generated),
                    "ttft_s": round(ttft_s, 6),
                    "tpot_s": None if tpot_s is None else round(tpot_s, 6),
                    "latency_s": round(latency_s, 6),
                    "peak_allocated_mb": round(peak_allocated / 2**20, 1),
                    "peak_reserved_mb": round(peak_reserved / 2**20, 1),
                    "text": text,
                },
                t=finished_at - event_base,
            )

        return RequestResult(
            request=request,
            submitted_at=submitted_at,
            first_token_at=first_token_at,
            finished_at=finished_at,
            prompt_tokens=prompt_tokens,
            output_tokens=len(generated),
            token_times=token_times,
            finish_reason=finish_reason,
            text=text,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
        )
