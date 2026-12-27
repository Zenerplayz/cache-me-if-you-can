from dataclasses import dataclass, field


@dataclass(frozen=True)
class Request:
    request_id: str
    user_id: str
    prompt: str
    max_tokens: int
    arrival_s: float = 0.0
    cancel_after_tokens: int | None = None


@dataclass
class RequestResult:
    request: Request
    submitted_at: float
    first_token_at: float
    finished_at: float
    prompt_tokens: int
    output_tokens: int
    token_times: list[float] = field(default_factory=list)
    finish_reason: str = "max_tokens"
    text: str = ""
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0
