from __future__ import annotations


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested

    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def pick_mesh_device(requested: str, inference_device: str) -> str:
    if requested != "auto":
        return requested
    if inference_device == "cuda":
        return "cuda"
    return "cpu"

