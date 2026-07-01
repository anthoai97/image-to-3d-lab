# TripoSplat GLB

Minimal image-to-GLB wrapper around TripoSplat. The runtime code is local to
this repository: `generate.py` calls the `triposplat_glb` package, and the
reference model/mesh implementation is vendored under `triposplat_glb/vendor/`.

## Run

Put an image in this folder as `input.png`, `input.jpg`, `input.jpeg`, or
`input.webp`, then run:

```bash
uv run generate.py
```

Or pass a path explicitly:

```bash
uv run generate.py path/to/image.png --output outputs/model.glb
```

The first run downloads the TripoSplat weights from `VAST-AI/TripoSplat` into
`models/triposplat/`. It does not download Python source files from GitHub at
runtime.

The weights are about 3.8 GB. CUDA with about 10 GB VRAM is recommended. CPU is
allowed as a fallback, but it will be very slow.

## Useful Options

```bash
uv run generate.py input.png --steps 20 --guidance-scale 3.0 --seed 42 --num-gaussians 65536 --mesh-resolution 192
uv run generate.py input.png --device cuda --mesh-device cuda
uv run generate.py input.png --save-splats
```

`--mesh-resolution` controls the Surface Nets grid used to turn splats into a
mesh. Try `160` for faster tests and `224` for more detail.

Each run also saves the model-preprocessed input beside the GLB as
`<output-name>.preprocessed.png`.

`--canvas-size` values below `1024` and `--latent-tokens` values below `8192`
are smoke-test/debug settings. They require `--smoke` and should not be used for
quality output.

## Sources

This CLI vendors the public TripoSplat pipeline from
`VAST-AI-Research/TripoSplat` and the splat-to-mesh path from
`lightningpixel/modly-triposplat-extension`. See `THIRD_PARTY_NOTICES.md`.

## Tests

```bash
uv run --no-project --with pytest python -m pytest -q
```
