import json
import struct
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_generate_entrypoint_has_no_runtime_source_downloader():
    source = (ROOT / "generate.py").read_text(encoding="utf-8")

    assert "raw.githubusercontent.com" not in source
    assert "urllib" not in source
    assert "SOURCE_FILES" not in source
    assert "urlretrieve" not in source


def test_validate_image_path_rejects_non_image_before_downloads(tmp_path):
    from triposplat_glb import paths

    readme = tmp_path / "README.md"
    readme.write_text("not an image", encoding="utf-8")

    with pytest.raises(SystemExit) as raised:
        paths.validate_image_path(readme)

    assert "supported image" in str(raised.value)


def test_resolve_output_path_defaults_to_outputs_with_glb_suffix(tmp_path, monkeypatch):
    from triposplat_glb import paths

    monkeypatch.setattr(paths, "DEFAULT_OUTPUT_DIR", tmp_path / "outputs")
    image = tmp_path / "chair.png"
    image.write_bytes(b"fake image")

    output = paths.resolve_output_path(None, image)

    assert output == (tmp_path / "outputs" / "chair.glb").resolve()


def test_resolve_output_path_rejects_non_glb_output(tmp_path):
    from triposplat_glb import paths

    image = tmp_path / "chair.png"
    image.write_bytes(b"fake image")
    output = tmp_path / "chair.obj"

    with pytest.raises(SystemExit) as raised:
        paths.resolve_output_path(output, image)

    assert ".glb" in str(raised.value)


def test_runtime_assets_do_not_download_source_code():
    from triposplat_glb import assets

    assert not hasattr(assets, "SOURCE_FILES")
    assert not hasattr(assets, "ensure_source_files")


def test_vendored_model_uses_package_relative_triposplat_import():
    source = (ROOT / "triposplat_glb" / "vendor" / "model.py").read_text(encoding="utf-8")

    assert "from .triposplat import _build_gaussians" in source
    assert "from triposplat import _build_gaussians" not in source


def test_cli_exposes_canvas_size_smoke_knob(monkeypatch):
    from triposplat_glb.settings import QUALITY_CANVAS_SIZE

    args = _parse_cli(monkeypatch)

    assert args.canvas_size == QUALITY_CANVAS_SIZE


def test_cli_exposes_latent_tokens_smoke_knob(monkeypatch):
    from triposplat_glb.settings import QUALITY_LATENT_TOKENS

    args = _parse_cli(monkeypatch)

    assert args.latent_tokens == QUALITY_LATENT_TOKENS


def test_cli_defaults_num_gaussians_to_65536(monkeypatch):
    from triposplat_glb.settings import DEFAULT_NUM_GAUSSIANS

    args = _parse_cli(monkeypatch)

    assert args.num_gaussians == DEFAULT_NUM_GAUSSIANS


def test_cli_defaults_sampling_guidance_and_seed(monkeypatch):
    from triposplat_glb.settings import DEFAULT_GUIDANCE_SCALE, DEFAULT_SEED, DEFAULT_STEPS

    args = _parse_cli(monkeypatch)

    assert args.steps == DEFAULT_STEPS
    assert args.guidance_scale == DEFAULT_GUIDANCE_SCALE
    assert args.seed == DEFAULT_SEED


def test_cli_rejects_reduced_latent_tokens_without_smoke(monkeypatch):
    from triposplat_glb import cli

    monkeypatch.setattr(sys, "argv", ["generate.py", "--latent-tokens", "512"])
    args = cli.parse_args()

    with pytest.raises(SystemExit) as raised:
        cli.validate_generation_settings(args)

    assert "--smoke" in str(raised.value)


def test_cli_rejects_reduced_canvas_without_smoke(monkeypatch):
    from triposplat_glb import cli

    monkeypatch.setattr(sys, "argv", ["generate.py", "--canvas-size", "256"])
    args = cli.parse_args()

    with pytest.raises(SystemExit) as raised:
        cli.validate_generation_settings(args)

    assert "--smoke" in str(raised.value)


def test_cli_allows_reduced_settings_with_smoke(monkeypatch):
    from triposplat_glb import cli

    monkeypatch.setattr(
        sys,
        "argv",
        ["generate.py", "--smoke", "--canvas-size", "256", "--latent-tokens", "512"],
    )
    args = cli.parse_args()

    cli.validate_generation_settings(args)


def test_preprocessed_image_path_sits_next_to_glb(tmp_path):
    from triposplat_glb import paths

    output = tmp_path / "sofa.glb"

    assert paths.preprocessed_image_path(output) == tmp_path / "sofa.preprocessed.png"


def test_cli_saves_preprocessed_image_sidecar():
    source = (ROOT / "triposplat_glb" / "cli.py").read_text(encoding="utf-8")

    assert "save_preprocessed_image(prepared, output)" in source


def test_pipeline_uses_guidance_scale_argument():
    source = (ROOT / "triposplat_glb" / "pipeline.py").read_text(encoding="utf-8")

    assert "guidance_scale=args.guidance_scale" in source


def test_pipeline_runs_stages_with_cache_clear_before_sampling():
    source = (ROOT / "triposplat_glb" / "pipeline.py").read_text(encoding="utf-8")

    assert "pipe.encode_image" in source
    assert "empty_device_cache(device)" in source
    assert "pipe.sample_latent" in source


def test_resolve_seed_preserves_explicit_seed():
    from triposplat_glb.pipeline import resolve_seed

    assert resolve_seed(42) == 42


def test_ensure_weights_no_download_lists_missing_expected_files(tmp_path):
    from triposplat_glb import assets

    with pytest.raises(SystemExit) as raised:
        assets.ensure_weights(tmp_path / "weights", no_download=True)

    message = str(raised.value)
    assert "triposplat_fp16.safetensors" in message
    assert "birefnet.safetensors" in message


def test_finalize_glb_material_adds_non_metallic_material(tmp_path):
    from triposplat_glb import mesh

    path = tmp_path / "mesh.glb"
    doc = {
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    path.write_bytes(_minimal_glb(doc))

    mesh.finalize_glb_material(path)

    updated = _read_glb_json(path)
    material = updated["materials"][0]["pbrMetallicRoughness"]
    assert material["metallicFactor"] == 0.0
    assert material["roughnessFactor"] == 1.0
    assert updated["meshes"][0]["primitives"][0]["material"] == 0


def _minimal_glb(doc: dict) -> bytes:
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    header = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(json_bytes))
    chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    return header + chunk


def _read_glb_json(path: Path) -> dict:
    raw = path.read_bytes()
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise AssertionError("expected a JSON chunk")
    return json.loads(raw[20 : 20 + json_len])


def _parse_cli(monkeypatch, argv=None):
    from triposplat_glb import cli

    monkeypatch.setattr(sys, "argv", argv or ["generate.py"])
    return cli.parse_args()
