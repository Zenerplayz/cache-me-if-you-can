from dataclasses import dataclass


@dataclass(frozen=True)
class EngineConfig:
    model_id: str = "Qwen/Qwen2.5-0.5B"
    dtype: str = "bfloat16"
    device: str = "cuda"
    seed: int = 0
    max_new_tokens: int = 256
