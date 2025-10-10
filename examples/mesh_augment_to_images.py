"""Mesh augmentation + 3D→2D render demo.

Flow:
  1) Load GLBs
  2) Create augmented datasets (rotate/scale) with suffixed IDs
  3) Combine original + augmented into a single dataset
  4) Normalize → screenshots → background → write

Run:
  python -m omniflow.examples.mesh_augment_to_images --models ./MODELS --out ./MODELS_AUG_OUT --size 512 --az 0 90 180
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
    MeshTransformRotate,
    MeshTransformUniformScale,
    MeshScreenshots,
    ImageTransformSetBackground,
    ImageWriterFolder,
)
from omniflow.utils.sources import SourceFolder
from omniflow.utils.destinations import DestinationLocal


def load_glbs(models_dir: str):
    return SourceFolder(modality="3d_mesh", path=models_dir, pattern="*.glb", recursive=False)


def rename_ids(ds: Dataset, suffix: str) -> Dataset:
    def gen() -> Iterator[Sample]:
        for s in ds.samples:
            yield Sample(id=f"{s.id}__{suffix}", modality=s.modality, content=s.content, metadata=s.metadata)
    return Dataset(samples=gen())


def chain_datasets(dsets: list[Dataset]) -> Dataset:
    def gen() -> Iterator[Sample]:
        for d in dsets:
            for s in d.samples:
                yield s
    return Dataset(samples=gen())


def run_combined_pipeline(ds: Dataset, out_dir: Path, size: int, fov: float, el: float, az: list[float], bg: str):
    pipe = (
        Pipeline(ds)
        .add(MeshTransformNormalizeMesh())
        .add(MeshScreenshots(provider="blender", elevation=el, azimuth=az, fov=fov, size=size, bg=None))
        .add(ImageTransformSetBackground(color=bg))
        .add(DestinationLocal(out_dir=out_dir))
    )
    pipe.compile()
    pipe.run(summary_out_path=out_dir / "summary.json", print_summary=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--el", type=float, default=15.0)
    ap.add_argument("--az", type=float, nargs="+", default=[0.0, 90.0, 180.0])
    ap.add_argument("--bg", type=str, default="#d0d0d0")
    args = ap.parse_args()

    source = load_glbs(args.models)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    variants = {
        "rot_y_90": MeshTransformRotate(axis="y", degrees=90),
        "rot_z_180": MeshTransformRotate(axis="z", degrees=180),
        "scale_120": MeshTransformUniformScale(factor=1.2),
    }

    augmented: list[Dataset] = []
    for suffix, step in variants.items():
        ds_aug = step(source)
        augmented.append(rename_ids(ds_aug, suffix))

    combined = chain_datasets([source] + augmented)
    az_list = [float(a) for a in args.az]
    run_combined_pipeline(combined, out_root, args.size, args.fov, args.el, az_list, args.bg)


if __name__ == "__main__":
    main()


