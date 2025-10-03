"""First-class destinations for Omniflow outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Callable

from ..types import Dataset, Sample, Modality
from ..step import PipelineStep, StepSignature, StepType


class DestinationLocal(PipelineStep):
    """Generic local writer that delegates to modality-specific writers.

    Currently supports 2d_image by writing PNGs to a folder using PIL.
    """
    def __init__(self, out_dir: str | Path, filename_template: str = "{id}.png", name: str = "dest.local", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.out_dir = Path(out_dir)
        self.filename_template = filename_template

    def _run(self, samples: Iterator[Sample], **params):
        try:
            from PIL import Image
        except Exception:
            raise RuntimeError("Pillow is required for DestinationLocal (image)")

        out_dir = Path(params.get("out_dir", self.out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        filename_template = params.get("filename_template", self.filename_template)

        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"DestinationLocal currently only supports 2d_image; got {sample.modality.value}")
            img = sample.content
            if not hasattr(img, "save"):
                raise ValueError("Expected PIL.Image-like object with save()")
            fname = filename_template.format(id=sample.id)
            img.save(str(out_dir / fname))
            yield sample


