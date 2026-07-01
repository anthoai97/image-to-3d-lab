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
    DEFAULT_QUALITY,
    DEFAULT_SEED,
    QUALITY_CANVAS_SIZE,
    QUALITY_LATENT_TOKENS,
    QUALITY_PRESETS,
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
        help="Output .glb path or sidecar base path. Defaults to outputs/<input-stem>.glb.",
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
    parser.add_argument(
        "--quality",
        default=DEFAULT_QUALITY,
        choices=tuple(QUALITY_PRESETS),
        help="Quality preset. high/ultra increase splats and mesh detail at higher VRAM/runtime cost.",
    )
    parser.add_argument(
        "--origin",
        action="store_true",
        help="Match upstream TripoSplat example: save 262144-gaussian .ply/.splat and skip GLB meshing.",
    )
    parser.add_argument(
        "--output-format",
        default="glb",
        choices=("glb", "splats", "both"),
        help="Export GLB mesh, upstream-style splat sidecars, or both.",
    )
    parser.add_argument("--steps", type=int, default=None, help="Euler flow sampling steps.")
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=DEFAULT_GUIDANCE_SCALE,
        help="Classifier-free-guidance strength.",
    )
    parser.add_argument(
        "--num-gaussians",
        type=int,
        default=None,
        help="Target splat count. Valid range: 32768 to 262144.",
    )
    parser.add_argument(
        "--mesh-resolution",
        type=int,
        default=None,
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
        default=None,
        help="Taubin smoothing iterations during reconstruction.",
    )
    parser.add_argument(
        "--mesh-smooth",
        type=float,
        default=None,
        help="Density blur sigma before meshing. Lower preserves detail; higher fills crevasses.",
    )
    parser.add_argument(
        "--mesh-color-smooth",
        type=float,
        default=None,
        help="Color-volume blur sigma. Use lower than --mesh-smooth for crisper texture.",
    )
    parser.add_argument(
        "--color-sharpen",
        type=float,
        default=None,
        help="Color weighting exponent during splat rasterization.",
    )
    parser.add_argument(
        "--scale-floor-frac",
        type=float,
        default=None,
        help="Minimum gaussian footprint as a fraction of median splat spacing.",
    )
    parser.add_argument(
        "--min-opacity",
        type=float,
        default=None,
        help="Drop splats below this opacity before meshing.",
    )
    parser.add_argument(
        "--level-bias",
        type=float,
        default=None,
        help="Iso-surface level multiplier. Lower can recover thin/weak geometry.",
    )
    parser.add_argument(
        "--mesh-kernel",
        type=int,
        default=None,
        help="Maximum gaussian raster kernel radius in voxels.",
    )
    parser.add_argument(
        "--save-splats",
        action="store_true",
        help="Write .ply and .splat debug sidecars before GLB conversion.",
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
    args = parser.parse_args()
    if args.origin:
        args.quality = "origin"
        args.output_format = "splats"
    apply_quality_preset(args)
    return args


def main() -> None:
    args = parse_args()
    validate_generation_settings(args)
    image = validate_image_path(args.image or find_default_image())
    output = resolve_output_path(args.output, image)

    start = time.time()
    weights_dir = ensure_weights(args.weights_dir, no_download=args.no_download)
    device = pick_device(args.device)
    mesh_device = pick_mesh_device(args.mesh_device, device) if args.output_format in ("glb", "both") else "cpu"
    pipe = build_pipeline(weights_dir, device)
    gaussian, prepared, _seed = run_triposplat(pipe, image, args)
    save_preprocessed_image(prepared, output)
    write_splats = args.save_splats or args.output_format in ("splats", "both")
    if write_splats:
        save_splat_sidecars(gaussian, output)

    if args.output_format in ("glb", "both"):
        gaussian_to_glb(
            gaussian,
            output,
            args.mesh_resolution,
            args.taubin,
            mesh_device,
            mesh_smooth=args.mesh_smooth,
            mesh_color_smooth=args.mesh_color_smooth,
            color_sharpen=args.color_sharpen,
            scale_floor_frac=args.scale_floor_frac,
            min_opacity=args.min_opacity,
            level_bias=args.level_bias,
            mesh_kernel=args.mesh_kernel,
        )
    else:
        log("Skipped GLB conversion; use a Gaussian splat viewer for the .ply/.splat output.")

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


def apply_quality_preset(args: argparse.Namespace) -> argparse.Namespace:
    preset = QUALITY_PRESETS[args.quality]
    for name, value in preset.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


def save_preprocessed_image(prepared, output: Path) -> Path:
    path = preprocessed_image_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    prepared.save(path)
    log(f"Preprocessed input: {path}")
    return path
