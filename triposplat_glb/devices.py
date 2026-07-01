from __future__ import annotations

from .console import log


def pick_device(requested: str) -> str:
    if requested == "cuda":
        ensure_cuda_available("CUDA was requested with --device cuda")
        return "cuda"
    if requested != "auto":
        return requested

    import torch

    if torch.cuda.is_available():
        return "cuda"
    warn_if_cpu_only_torch(torch)
    return "cpu"


def pick_mesh_device(requested: str, inference_device: str) -> str:
    if requested == "cuda":
        ensure_cuda_available("CUDA was requested with --mesh-device cuda")
        return "cuda"
    if requested != "auto":
        return requested
    if inference_device == "cuda":
        return "cuda"
    return "cpu"


def ensure_cuda_available(context: str) -> None:
    import torch

    if torch.cuda.is_available():
        return

    reason = "the installed PyTorch build does not expose CUDA"
    if torch_cuda_version(torch) is None:
        reason = "the installed PyTorch build is CPU-only"
    raise SystemExit(f"{context}, but {reason}.")


def warn_if_cpu_only_torch(torch) -> None:
    if torch_cuda_version(torch) is None:
        log("CUDA not available from this PyTorch install; falling back to CPU.")


def torch_cuda_version(torch) -> str | None:
    version = getattr(torch, "version", None)
    return getattr(version, "cuda", None)

