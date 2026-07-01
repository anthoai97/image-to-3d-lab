from __future__ import annotations

from pathlib import Path

from .console import log


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS_DIR = ROOT / "models" / "triposplat"

WEIGHT_FILES = (
    "diffusion_models/triposplat_fp16.safetensors",
    "vae/triposplat_vae_decoder_fp16.safetensors",
    "clip_vision/dino_v3_vit_h.safetensors",
    "vae/flux2-vae.safetensors",
    "background_removal/birefnet.safetensors",
)


def ensure_weights(weights_dir: Path, no_download: bool) -> Path:
    weights_dir = weights_dir.expanduser().resolve()
    missing = [rel for rel in WEIGHT_FILES if not (weights_dir / rel).exists()]
    if not missing:
        return weights_dir

    if no_download:
        raise SystemExit(
            "Missing weights:\n"
            + "\n".join(f"  {weights_dir / rel}" for rel in missing)
            + "\nRerun without --no-download to fetch them."
        )

    log("Downloading TripoSplat weights from VAST-AI/TripoSplat")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="VAST-AI/TripoSplat",
        local_dir=str(weights_dir),
        allow_patterns=list(WEIGHT_FILES),
    )

    still_missing = [rel for rel in WEIGHT_FILES if not (weights_dir / rel).exists()]
    if still_missing:
        raise SystemExit(
            "Weight download finished but these files are still missing:\n"
            + "\n".join(f"  {weights_dir / rel}" for rel in still_missing)
        )
    return weights_dir

