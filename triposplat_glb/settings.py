DEFAULT_STEPS = 20
DEFAULT_GUIDANCE_SCALE = 3.0
DEFAULT_NUM_GAUSSIANS = 65_536
DEFAULT_MESH_RESOLUTION = 192
DEFAULT_SEED = 42
DEFAULT_TAUBIN = 12

QUALITY_CANVAS_SIZE = 1024
QUALITY_LATENT_TOKENS = 8192

DEFAULT_QUALITY = "balanced"

QUALITY_PRESETS = {
    "balanced": {
        "steps": DEFAULT_STEPS,
        "num_gaussians": DEFAULT_NUM_GAUSSIANS,
        "mesh_resolution": DEFAULT_MESH_RESOLUTION,
        "taubin": DEFAULT_TAUBIN,
        "mesh_smooth": 0.7,
        "mesh_color_smooth": None,
        "color_sharpen": 2.0,
        "scale_floor_frac": 0.9,
        "min_opacity": 0.02,
        "level_bias": 0.4,
        "mesh_kernel": 5,
    },
    "origin": {
        "steps": DEFAULT_STEPS,
        "num_gaussians": 262_144,
        "mesh_resolution": DEFAULT_MESH_RESOLUTION,
        "taubin": DEFAULT_TAUBIN,
        "mesh_smooth": 0.7,
        "mesh_color_smooth": None,
        "color_sharpen": 2.0,
        "scale_floor_frac": 0.9,
        "min_opacity": 0.02,
        "level_bias": 0.4,
        "mesh_kernel": 5,
    },
    "high": {
        "steps": 30,
        "num_gaussians": 262_144,
        "mesh_resolution": 224,
        "taubin": 6,
        "mesh_smooth": 0.45,
        "mesh_color_smooth": 0.2,
        "color_sharpen": 2.4,
        "scale_floor_frac": 0.65,
        "min_opacity": 0.015,
        "level_bias": 0.4,
        "mesh_kernel": 5,
    },
    "ultra": {
        "steps": 40,
        "num_gaussians": 262_144,
        "mesh_resolution": 256,
        "taubin": 4,
        "mesh_smooth": 0.35,
        "mesh_color_smooth": 0.12,
        "color_sharpen": 2.6,
        "scale_floor_frac": 0.5,
        "min_opacity": 0.01,
        "level_bias": 0.4,
        "mesh_kernel": 6,
    },
}

FLOW_SHIFT = 3.0
RANDOM_SEED = -1

