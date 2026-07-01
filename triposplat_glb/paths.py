from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def find_default_image() -> Path:
    for name in ("input.png", "input.jpg", "input.jpeg", "input.webp", "input.bmp"):
        path = ROOT / name
        if path.exists():
            return path

    images = sorted(p for p in ROOT.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if len(images) == 1:
        return images[0]

    raise SystemExit(
        "No input image supplied. Pass one, or put a single image here named input.png/jpg/jpeg/webp."
    )


def validate_image_path(image: Path) -> Path:
    image = image.expanduser().resolve()
    if not image.exists():
        raise SystemExit(f"Input image not found: {image}")
    if image.suffix.lower() not in IMAGE_EXTS:
        raise SystemExit(f"Input does not look like a supported image: {image}")
    return image


def resolve_output_path(output: Path | None, image: Path) -> Path:
    if output is None:
        output = DEFAULT_OUTPUT_DIR / f"{image.stem}.glb"
    output = output.expanduser().resolve()
    if output.suffix.lower() != ".glb":
        raise SystemExit(f"Output path must end in .glb: {output}")
    return output


def preprocessed_image_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}.preprocessed.png")
