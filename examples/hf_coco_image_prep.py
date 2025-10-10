"""Minimal COCO image prep demo with Hugging Face Datasets.

Flow:
  - Load a small slice of COCO (validation split)
  - Convert to PIL images
  - Resize to 512 with letterboxing, center crop to 512x512 (optional),
  - Basic QC (size, coverage), filter by min resolution/aspect if desired
  - Write a quick summary to stdout

Run:
  python -m omniflow.examples.hf_coco_image_prep --out ./OUT_CLEAN --limit 100

Notes:
  - Requires `datasets` and `pillow` packages.
  - This script writes no images by default; it's focused on transforms/QC.
    You can add `ImageWriterFolder` to persist samples.
"""

from __future__ import annotations

import argparse
from typing import Iterator
from datasets import load_dataset
from PIL import Image

# Make repo root importable when running as a script from various cwd's
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omniflow.pipeline import Pipeline
from omniflow.steps import (
    ImageTransformResizeTo,
    ImageTransformCenterCrop,
    ImageQCSize,
    ImageQCCoverage,
    ImageCleanMinResolution,
    ImageCleanAspectRatioRange,
    # LabelVisionToText,  # Optional labeling step (see below)
)
from omniflow.utils.sources import SourceHF
from omniflow.utils.destinations import DestinationLocal


def coco_to_dataset(limit: int | None = None):
    return SourceHF(modality="2d_image", dataset="detection-datasets/coco", split="val", streaming=True, limit=limit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=None, help="Optional output dir for images (not used in this minimal demo)")
    ap.add_argument("--limit", type=int, default=10, help="Limit number of samples for a fast demo")
    args = ap.parse_args()

    source = coco_to_dataset(limit=args.limit)

    pipe = (
        Pipeline(source)
        .add(ImageTransformResizeTo(size=512, keep_aspect=True))
        # Comment in if you prefer a strict 512x512 crop
        # .add(ImageTransformCenterCrop(size=512))
        .add(ImageQCSize(min_width=256, min_height=256))
        .add(ImageQCCoverage(min_coverage=0.05))
        .add(ImageCleanMinResolution(min_width=256, min_height=256))
        .add(ImageCleanAspectRatioRange(min_ratio=0.5, max_ratio=2.0))
        .add(DestinationLocal(out_dir="./OUT"))
    )

    # Optional: add captions using provider-based labeling (uncomment to use)
    # from omniflow.steps.labeling import LabelVisionToText
    # pipe = pipe.add(LabelVisionToText(
    #     provider="gemini", model="gemini-2.5-flash-lite", profile="sdxl"
    # ))

    pipe.compile()
    pipe.run(summary_out_path=None, print_summary=True)


if __name__ == "__main__":
    main()


