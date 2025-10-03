from typing import Iterator

try:
    from PIL import Image
except Exception:
    Image = None

from ..types import Sample, Modality
from ..step import PipelineStep, StepSignature, StepType


class ImageCleanMinResolution(PipelineStep):
    """Drop images below minimum side or area constraints.

    Input: 2d_image (PIL.Image)
    Output: 2d_image (PIL.Image)
    Arity: one_to_one (drops failing samples)

    Behavior:
        If an image fails, it is omitted from the stream (no Sample yielded).
    """
    def __init__(self, min_width: int | None = None, min_height: int | None = None, min_area: int | None = None, name: str = "clean.image.min_resolution", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.CLEAN, signature, **common_params)
        self.min_width = min_width
        self.min_height = min_height
        self.min_area = min_area

    def _run(self, samples: Iterator[Sample], **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image cleaners")
        min_w = params.get("min_width", self.min_width)
        min_h = params.get("min_height", self.min_height)
        min_area = params.get("min_area", self.min_area)
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            w, h = img.size
            area = w * h
            if (min_w is not None and w < min_w) or (min_h is not None and h < min_h) or (min_area is not None and area < min_area):
                # Drop sample
                continue
            yield Sample(id=sample.id, modality=sample.modality, content=img, metadata=sample.metadata)


class ImageCleanAspectRatioRange(PipelineStep):
    """Keep images whose aspect ratio ``w/h`` lies within ``[min_ratio, max_ratio]``.

    Input: 2d_image (PIL.Image)
    Output: 2d_image (PIL.Image)
    Arity: one_to_one (drops failing samples)
    """
    def __init__(self, min_ratio: float = 0.5, max_ratio: float = 2.0, name: str = "clean.image.aspect_ratio_range", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.CLEAN, signature, **common_params)
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

    def _run(self, samples: Iterator[Sample], **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image cleaners")
        min_ratio = float(params.get("min_ratio", self.min_ratio))
        max_ratio = float(params.get("max_ratio", self.max_ratio))
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            w, h = img.size
            ratio = (w / h) if h > 0 else 0.0
            if ratio < min_ratio or ratio > max_ratio:
                continue
            yield Sample(id=sample.id, modality=sample.modality, content=img, metadata=sample.metadata)


