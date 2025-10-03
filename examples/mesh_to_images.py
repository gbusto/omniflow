"""Minimal 3D→2D conversion demo.

Loads a directory of .glb files, renders screenshots with the Blender provider,
composites background, and prints a summary. Requires BLENDER_PATH or auto-detect.

Run:
  python -m omniflow.examples.mesh_to_images --models ./MODELS --size 512 --out ./MODELS_OUT --az 0 45 90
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
    ImageWriterFolder,
)
from omniflow.utils.sources import SourceFolder
from omniflow.utils.destinations import DestinationLocal


def load_glb_dir(models_dir: str):
    return SourceFolder(modality="3d_mesh", path=models_dir, pattern="*.glb", recursive=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, required=True, help="Directory of .glb files")
    ap.add_argument("--out", type=str, required=True, help="Output directory for images")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--el", type=float, default=15.0)
    ap.add_argument("--az", type=float, nargs="+", default=[0.0, 45.0, 90.0])
    ap.add_argument("--bg", type=str, default="#d0d0d0")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    source = load_glb_dir(args.models)

    pipe = (
        Pipeline(source)
        .add(MeshTransformNormalizeMesh())
        .add(MeshScreenshots(elevation=args.el, azimuth=args.az, fov=args.fov, size=args.size, bg=None))
        .add(ImageTransformSetBackground(color=args.bg))
        .add(DestinationLocal(out_dir=args.out))
    )

    pipe.compile()
    pipe.run(summary_out_path=None, print_summary=True)


if __name__ == "__main__":
    main()


