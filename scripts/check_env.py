import argparse
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify Python, PyTorch CUDA, GPU, and model load/generation."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Stop after GPU checks (no model download).",
    )
    args = parser.parse_args()

    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__} (CUDA build: {torch.version.cuda})")
    if not torch.cuda.is_available():
        print("CUDA available: False")
        print("FAIL: PyTorch cannot see the GPU.")
        return 1

    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    print("CUDA available: True")
    print(f"GPU: {props.name} ({total / 2**30:.2f} GiB VRAM, {free / 2**30:.2f} GiB free)")
    print(f"Compute capability: {props.major}.{props.minor}")
    print(f"bfloat16 supported: {torch.cuda.is_bf16_supported()}")
    if args.skip_model:
        return 0

    import transformers
    from engine.config import EngineConfig
    from engine.model_runner import ModelRunner
    from engine.request import Request

    print(f"transformers: {transformers.__version__}")
    config = EngineConfig(model_id=args.model_id)
    start = time.perf_counter()
    runner = ModelRunner(config)
    load_s = time.perf_counter() - start
    params = sum(p.numel() for p in runner.model.parameters())
    print(f"Model loaded: {config.model_id} | {params / 1e6:.1f}M params | {load_s:.2f}s")

    request = Request(
        request_id="check-000",
        user_id="env",
        prompt="Explain in one sentence why a GPU can serve many requests faster than one.",
        max_tokens=8,
        arrival_s=0.0,
    )
    result = runner.generate(request)
    print(f"Generated ({result.output_tokens} tokens): {result.text.strip()!r}")
    print(f"TTFT: {result.first_token_at - result.submitted_at:.3f}s")
    print(
        f"Peak allocated: {result.peak_allocated_bytes / 2**20:.1f} MiB | "
        f"reserved: {result.peak_reserved_bytes / 2**20:.1f} MiB"
    )
    print("Environment OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
