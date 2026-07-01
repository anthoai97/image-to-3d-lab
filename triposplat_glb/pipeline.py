from __future__ import annotations

import random
from argparse import Namespace
from pathlib import Path

from .console import log
from .settings import FLOW_SHIFT, RANDOM_SEED


def build_pipeline(weights_dir: Path, device: str):
    from .vendor.triposplat import TripoSplatPipeline

    log(f"Loading TripoSplat on {device}")
    return TripoSplatPipeline(
        ckpt_path=str(weights_dir / "diffusion_models" / "triposplat_fp16.safetensors"),
        decoder_path=str(weights_dir / "vae" / "triposplat_vae_decoder_fp16.safetensors"),
        dinov3_path=str(weights_dir / "clip_vision" / "dino_v3_vit_h.safetensors"),
        flux2_vae_encoder_path=str(weights_dir / "vae" / "flux2-vae.safetensors"),
        rmbg_path=str(weights_dir / "background_removal" / "birefnet.safetensors"),
        device=device,
    )


def run_triposplat(pipe, image: Path, args: Namespace):
    from .vendor import triposplat
    import torch

    triposplat._CANVAS_SIZE = int(args.canvas_size)
    device = str(pipe._device)
    configure_latent_tokens(pipe, int(args.latent_tokens))
    seed = resolve_seed(args.seed)
    log(
        f"Generating gaussians from {image.name} "
        f"(seed={seed}, steps={args.steps}, canvas={triposplat._CANVAS_SIZE})"
    )

    def progress(step: int, total: int) -> None:
        print(f"\r[triposplat-glb] sampling {step}/{total}", end="", flush=True)
        if step >= total:
            print("", flush=True)

    generator = torch.Generator(device=pipe._device).manual_seed(seed)
    prepared = pipe.preprocess_image(str(image), erode_radius=1)
    cond = pipe.encode_image(prepared, generator=generator)
    empty_device_cache(device)
    out = pipe.sample_latent(
        cond,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        shift=FLOW_SHIFT,
        generator=generator,
        show_progress=False,
        callback=progress,
    )
    empty_device_cache(device)
    gaussian = pipe.decode_latent(out["latent"], num_gaussians=args.num_gaussians)
    return gaussian, prepared, seed


def resolve_seed(seed: int) -> int:
    if seed == RANDOM_SEED:
        return random.randint(0, 2**31 - 1)
    return seed


def empty_device_cache(device: str) -> None:
    import torch

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def configure_latent_tokens(pipe, latent_tokens: int) -> None:
    if latent_tokens <= 0:
        raise SystemExit("--latent-tokens must be positive")

    flow = pipe.flow_model
    if latent_tokens == flow.q_token_length:
        return

    import torch

    flow.q_token_length = latent_tokens
    sobol = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=123).draw(latent_tokens)
    flow.pos_pe = sobol.unsqueeze(0).to(device=flow.device, dtype=flow.pos_pe.dtype)
