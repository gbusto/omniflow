"""Minimal 3D→2D conversion demo (simple and runnable).

Loads `.glb` files, renders screenshots with the Blender provider, composites a
background, and writes images. Requires BLENDER_PATH or auto-detect.

Usage:
  python -m omniflow.examples.mesh_to_images --models ./MODELS --out ./MODELS_OUT
If flags are omitted, defaults to ./MODELS and ./MODELS_OUT.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator
import trimesh

# Make repo root importable when running as a script from various cwd's
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omniflow.pipeline import Pipeline
from omniflow.steps import (
    MeshTransformNormalizeMesh,
    MeshScreenshots,
    ImageTransformSetBackground,
)
from omniflow.steps.labeling import LabelVisionToTextStableDiffusion
from omniflow.utils.sources import SourceFolder
from omniflow.utils.destinations import DestinationLocal


def load_glb_dir(models_dir: str):
    return SourceFolder(modality="3d_mesh", path=models_dir, pattern="*.glb", recursive=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default=str(Path("./MODELS").resolve()), help="Directory of .glb files")
    ap.add_argument("--out", type=str, default=str(Path("./MODELS_OUT").resolve()), help="Output directory for images")
    args = ap.parse_args()

    # Sensible render defaults
    size = 512
    fov = 35.0
    el = 15.0
    az = [0.0, 45.0, 90.0]
    bg = "#d0d0d0"

    source = load_glb_dir(args.models)

    # Captioning defaults (requires GEMINI_API_KEY or choose another provider)
    caption_provider = "gemini"
    caption_model = "gemini-2.5-flash-lite"

    pipe = (
        Pipeline(source)
        .add(MeshTransformNormalizeMesh())
        .add(MeshScreenshots(provider="blender", elevation=el, azimuth=az, fov=fov, size=size, bg=None))
        .add(ImageTransformSetBackground(color=bg))
        .add(LabelVisionToTextStableDiffusion(provider=caption_provider, model=caption_model, context_hint="3D render"))
        .add(DestinationLocal(out_dir=args.out))
    )

    pipe.compile()
    pipe.run(summary_out_path=None, print_summary=True)


if __name__ == "__main__":
    main()