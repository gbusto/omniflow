"""Safe image augmentations demo with Hugging Face Datasets.

Flow:
  1) Load a small slice of COCO (validation split)
  2) Create augmented datasets (flip/rotate) with suffixed IDs
  3) Combine original + augmented into a single dataset
  4) Run a simple prep pipeline and write outputs

Run:
  python -m omniflow.examples.hf_image_augment --out ./OUT_AUG --limit 24

Notes:
  - Requires `datasets` and `pillow` packages.
  - This demonstrates deterministic, label-safe augmentations for generic tasks.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator
from datasets import load_dataset

# Make repo root importable when running as a script from various cwd's
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omniflow.pipeline import Pipeline
from omniflow.steps import (
    ImageTransformResizeTo,
    ImageTransformFlipHorizontal,
    ImageTransformFlipVertical,
    ImageTransformRotate,
    ImageWriterFolder,
)
from omniflow.utils.sources import SourceHF
from omniflow.utils.destinations import DestinationLocal


def hf_images_list(limit: int | None = None) -> list[Sample]:
    eff_limit = max(0, int(limit)) if limit is not None else None
    samples: list[Sample] = []
    try:
        ds_stream = load_dataset("detection-datasets/coco", split="validation", streaming=True)
        i = 0
        for row in ds_stream:
            if eff_limit is not None and i >= eff_limit:
                break
            samples.append(Sample(id=f"coco_{i}", modality=Modality.IMAGE, content=row["image"], metadata={"source": "coco"}))
            i += 1
        return samples
    except Exception:
        ds = load_dataset("detection-datasets/coco", split="validation")
        if eff_limit is not None and eff_limit > 0:
            ds = ds.select(range(min(eff_limit, len(ds))))
        for i, row in enumerate(ds):
            samples.append(Sample(id=f"coco_{i}", modality=Modality.IMAGE, content=row["image"], metadata={"source": "coco"}))
        return samples


from omniflow.types import Sample, Dataset, Modality
def dataset_from_list(items: list[Sample]) -> Dataset:
    def gen() -> Iterator[Sample]:
        for s in items:
            yield s
    return Dataset(samples=gen())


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


def run_combined_pipeline(ds: Dataset, out_root: Path) -> None:
    pipe = (
        Pipeline(ds)
        .add(ImageTransformResizeTo(size=256, keep_aspect=True))
        .add(DestinationLocal(out_dir=str(out_root)))
    )
    pipe.compile()
    pipe.run(summary_out_path=out_root / "summary.json", print_summary=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    base_list = hf_images_list(limit=args.limit)
    base_ds = dataset_from_list(base_list)

    # Build augmented datasets with suffixed IDs
    aug_steps = {
        "flip_h": ImageTransformFlipHorizontal(),
        "flip_v": ImageTransformFlipVertical(),
        "rot90cw": ImageTransformRotate(degrees=90, clockwise=True),
        "rot180": ImageTransformRotate(degrees=180, clockwise=True),
        "rot270cw": ImageTransformRotate(degrees=270, clockwise=True),
    }

    aug_dsets: list[Dataset] = []
    for suffix, step in aug_steps.items():
        fresh_ds = dataset_from_list(base_list)  # new iterator each time
        aug_ds = step(fresh_ds)
        aug_dsets.append(rename_ids(aug_ds, suffix))

    combined = chain_datasets([base_ds] + aug_dsets)
    run_combined_pipeline(combined, out_root)


if __name__ == "__main__":
    main()


