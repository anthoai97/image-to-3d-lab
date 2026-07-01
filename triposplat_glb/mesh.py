from __future__ import annotations

import json
import struct
from pathlib import Path

from .console import log


def gaussian_to_glb(
    gaussian,
    output_path: Path,
    resolution: int,
    taubin: int,
    device: str,
    *,
    mesh_smooth: float = 0.7,
    mesh_color_smooth: float | None = None,
    color_sharpen: float = 2.0,
    scale_floor_frac: float = 0.9,
    min_opacity: float = 0.02,
    level_bias: float = 0.4,
    mesh_kernel: int = 5,
) -> None:
    import numpy as np
    import torch
    import trimesh

    from .vendor.splat_mesh import _C0, splat_to_mesh

    output_path.parent.mkdir(parents=True, exist_ok=True)

    xyz = gaussian.get_xyz.detach().float()
    opacity = gaussian.get_opacity.detach().reshape(-1).float()
    scale = gaussian.get_scaling.detach().float()
    quat = (gaussian._rotation + gaussian.rots_bias[None, :]).detach().float()
    rgb = (gaussian._features_dc[:, 0, :].detach().float() * _C0 + 0.5).clamp(0, 1)

    def reconstruct(on_device: str):
        d = torch.device(on_device)
        return splat_to_mesh(
            xyz.to(d),
            opacity.to(d),
            scale.to(d),
            quat.to(d),
            rgb.to(d),
            resolution=resolution,
            device=d,
            kernel=mesh_kernel,
            level_bias=level_bias,
            min_opacity=min_opacity,
            color_sharpen=color_sharpen,
            taubin=taubin,
            scale_floor_frac=scale_floor_frac,
            vol_smooth=mesh_smooth,
            vol_smooth_color=mesh_color_smooth,
        )

    log(
        f"Reconstructing mesh on {device} "
        f"(resolution={resolution}, smooth={mesh_smooth}, taubin={taubin})"
    )
    try:
        result = reconstruct(device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        log("CUDA ran out of memory during meshing; retrying on CPU")
        result = reconstruct("cpu")

    if result is None:
        raise RuntimeError("Splat-to-mesh reconstruction produced no surface.")

    verts, faces, colors = result

    # TripoSplat's splat frame is Z-up. glTF is Y-up.
    y_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32)
    verts = verts @ y_up

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    rgba = np.concatenate(
        [
            (np.clip(colors, 0, 1) * 255).astype(np.uint8),
            np.full((len(colors), 1), 255, dtype=np.uint8),
        ],
        axis=1,
    )
    mesh.visual.vertex_colors = rgba

    log(f"Exporting {output_path}")
    mesh.export(str(output_path))
    finalize_glb_material(output_path)


def finalize_glb_material(path: Path) -> None:
    """Give vertex-color GLBs an explicit non-metallic material."""
    raw = path.read_bytes()
    magic, version, _total = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        return
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        return

    doc = json.loads(raw[20 : 20 + json_len])
    if not doc.get("materials"):
        doc["materials"] = [
            {
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "doubleSided": False,
            }
        ]
    for mesh_def in doc.get("meshes", []):
        for prim in mesh_def.get("primitives", []):
            prim.setdefault("material", 0)

    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    rest = raw[20 + json_len :]
    out = (
        struct.pack("<III", magic, version, 12 + 8 + len(json_bytes) + len(rest))
        + struct.pack("<II", len(json_bytes), json_type)
        + json_bytes
        + rest
    )
    path.write_bytes(out)


def save_splat_sidecars(gaussian, output_path: Path) -> None:
    ply_path = output_path.with_suffix(".ply")
    splat_path = output_path.with_suffix(".splat")
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"Writing debug splats: {ply_path.name} and {splat_path.name}")
    gaussian.save_ply(str(ply_path))
    gaussian.save_splat(str(splat_path))

