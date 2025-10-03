import math
from typing import Any, List, Tuple

from omniflow.step import PipelineStep, StepSignature, StepType
from ..types import Sample, Modality

try:
    from PIL import Image, ImageColor
except Exception:
    Image = None
    ImageColor = None

class ImageTransformStep(PipelineStep):
    """Base class for image transformation steps."""
    pass


class ImageTransformSetBackground(ImageTransformStep):
    """Composite an RGBA image over a solid color and return RGB.

    Input: 2d_image (expects PIL.Image)
    Output: 2d_image (PIL.Image)
    Arity: one_to_one
    """
    def __init__(self, color: str = "#d0d0d0", name: str = "xform.image.set_background", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.color = color

    def _run(self, samples, **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image transforms")
        color = params.get("color", self.color)
        rgb = ImageColor.getrgb(color)
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            if img.mode == "RGBA":
                bg = Image.new("RGB", img.size, rgb)
                out = Image.alpha_composite(bg.convert("RGBA"), img).convert("RGB")
            else:
                out = img.convert("RGB")
            yield Sample(id=sample.id, modality=sample.modality, content=out, metadata=sample.metadata)


class ImageTransformSetMode(ImageTransformStep):
    """Convert image mode, e.g., to RGB or RGBA.

    Input: 2d_image (PIL.Image)
    Output: 2d_image (PIL.Image)
    Arity: one_to_one
    """
    def __init__(self, mode: str = "RGB", name: str = "xform.image.set_mode", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.mode = mode

    def _run(self, samples, **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image transforms")
        target_mode = params.get("mode", self.mode)
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            out = img.convert(target_mode)
            yield Sample(id=sample.id, modality=sample.modality, content=out, metadata=sample.metadata)
