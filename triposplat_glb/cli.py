from __future__ import annotations

import argparse
import time
from pathlib import Path

from .assets import DEFAULT_WEIGHTS_DIR, ensure_weights
from .console import log
from .devices import pick_device, pick_mesh_device
from .mesh import gaussian_to_glb, save_splat_sidecars
from .paths import (
    find_default_image,
    preprocessed_image_path,
    resolve_output_path,
    validate_image_path,
)
from .pipeline import build_pipeline, run_triposplat
from .settings import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_MESH_RESOLUTION,
    DEFAULT_NUM_GAUSSIANS,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    DEFAULT_TAUBIN,
    QUALITY_CANVAS_SIZE,
    QUALITY_LATENT_TOKENS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a vertex-colored GLB mesh from one image using TripoSplat.",
    )
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        help="Input image. If omitted, generate.py looks for input.png/jpg/jpeg/webp.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output .glb path. Defaults to outputs/<input-stem>.glb.",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR,
        help="Where model weights are stored.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "cpu", "mps"),
        help="Device for TripoSplat inference. auto prefers CUDA, then CPU.",
    )
    parser.add_argument(
        "--mesh-device",
        default="auto",
        choices=("auto", "cuda", "cpu", "mps"),
        help="Device for splat-to-mesh conversion. auto follows --device when possible.",
    )
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Euler flow sampling steps.")
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=DEFAULT_GUIDANCE_SCALE,
        help="Classifier-free-guidance strength.",
    )
    parser.add_argument(
        "--num-gaussians",
        type=int,
        default=DEFAULT_NUM_GAUSSIANS,
        help="Target splat count. Valid range: 32768 to 262144.",
    )
    parser.add_argument(
        "--mesh-resolution",
        type=int,
        default=DEFAULT_MESH_RESOLUTION,
        help="Surface Nets density grid resolution. Try 160, 192, or 224.",
    )
    parser.add_argument(
        "--canvas-size",
        type=int,
        default=QUALITY_CANVAS_SIZE,
        help="Image encoder canvas size. Keep 1024 for quality; lower values require --smoke.",
    )
    parser.add_argument(
        "--latent-tokens",
        type=int,
        default=QUALITY_LATENT_TOKENS,
        help="Flow latent token count. Keep 8192 for quality; lower values require --smoke.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="-1 picks a random seed.")
    parser.add_argument(
        "--taubin",
        type=int,
        default=DEFAULT_TAUBIN,
        help="Taubin smoothing iterations during reconstruction.",
    )
    parser.add_argument(
        "--save-splats",
        action="store_true",
        help="Also write .ply and .splat sidecars next to the GLB.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Allow reduced canvas/latent settings for wiring tests only.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading missing weight files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_generation_settings(args)
    image = validate_image_path(args.image or find_default_image())
    output = resolve_output_path(args.output, image)

    start = time.time()
    weights_dir = ensure_weights(args.weights_dir, no_download=args.no_download)
    device = pick_device(args.device)
    mesh_device = pick_mesh_device(args.mesh_device, device)
    pipe = build_pipeline(weights_dir, device)
    gaussian, prepared, _seed = run_triposplat(pipe, image, args)
    save_preprocessed_image(prepared, output)
    gaussian_to_glb(gaussian, output, args.mesh_resolution, args.taubin, mesh_device)

    if args.save_splats:
        save_splat_sidecars(gaussian, output)

    log(f"Done in {time.time() - start:.1f}s: {output}")


def validate_generation_settings(args: argparse.Namespace) -> None:
    if args.smoke:
        return

    smoke_only_changes = []
    if int(args.canvas_size) != QUALITY_CANVAS_SIZE:
        smoke_only_changes.append("--canvas-size")
    if int(args.latent_tokens) != QUALITY_LATENT_TOKENS:
        smoke_only_changes.append("--latent-tokens")

    if smoke_only_changes:
        changed = ", ".join(smoke_only_changes)
        raise SystemExit(f"{changed} changed from quality defaults; pass --smoke if you knowingly want a debug run.")


def save_preprocessed_image(prepared, output: Path) -> Path:
    path = preprocessed_image_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    prepared.save(path)
    log(f"Preprocessed input: {path}")
    return path
