import torch

from engine.naive_server import is_oom_error


def test_is_oom_error_detects_cuda_oom_message():
    assert is_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 260.00 MiB."))
    assert is_oom_error(RuntimeError("HIP out of memory"))
    assert not is_oom_error(RuntimeError("expected all tensors to be on the same device"))
    assert not is_oom_error(ValueError("bad shape"))


def test_is_oom_error_detects_torch_oom_exception():
    exc = torch.OutOfMemoryError("allocator refused")
    assert is_oom_error(exc)
