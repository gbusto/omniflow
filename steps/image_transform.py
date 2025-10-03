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


class ImageTransformResizeTo(ImageTransformStep):
    """Resize to a target size (square or WxH).

    Input: 2d_image (PIL.Image)
    Output: 2d_image (PIL.Image)
    Arity: one_to_one

    Args:
        size: Target size as an integer (square) or tuple ``(width, height)``.
        keep_aspect: If True, applies letterboxing to preserve aspect ratio.
          Pads with transparent black for RGBA or black for RGB.
    """
    def __init__(self, size: int | tuple[int, int], keep_aspect: bool = False, name: str = "xform.image.resize_to", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.size = size
        self.keep_aspect = keep_aspect

    def _run(self, samples, **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image transforms")
        size = params.get("size", self.size)
        keep_aspect = params.get("keep_aspect", self.keep_aspect)
        if isinstance(size, int):
            target_w = target_h = size
        else:
            target_w, target_h = size
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            if not keep_aspect:
                out = img.resize((target_w, target_h), Image.BICUBIC)
            else:
                # letterbox: scale to fit, then paste onto canvas
                src_w, src_h = img.size
                scale = min(target_w / src_w, target_h / src_h)
                new_w, new_h = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
                resized = img.resize((new_w, new_h), Image.BICUBIC)
                mode = "RGBA" if img.mode == "RGBA" else "RGB"
                bg_color = (0, 0, 0, 0) if mode == "RGBA" else (0, 0, 0)
                canvas = Image.new(mode, (target_w, target_h), bg_color)
                offset = ((target_w - new_w) // 2, (target_h - new_h) // 2)
                canvas.paste(resized, offset)
                out = canvas
            yield Sample(id=sample.id, modality=sample.modality, content=out, metadata=sample.metadata)


class ImageTransformCenterCrop(ImageTransformStep):
    """Center crop to a target size (square or WxH).

    Input: 2d_image (PIL.Image)
    Output: 2d_image (PIL.Image)
    Arity: one_to_one

    Notes:
        If the input image is smaller than the target in any dimension, the
        result is padded to the requested size (transparent for RGBA, black for RGB).
    """
    def __init__(self, size: int | tuple[int, int], name: str = "xform.image.center_crop", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.size = size

    def _run(self, samples, **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image transforms")
        size = params.get("size", self.size)
        if isinstance(size, int):
            target_w = target_h = size
        else:
            target_w, target_h = size
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            w, h = img.size
            left = max(0, (w - target_w) // 2)
            top = max(0, (h - target_h) // 2)
            right = min(w, left + target_w)
            bottom = min(h, top + target_h)
            out = img.crop((left, top, right, bottom))
            # If input smaller than target, pad to exact size for determinism
            if out.size != (target_w, target_h):
                mode = "RGBA" if img.mode == "RGBA" else "RGB"
                bg_color = (0, 0, 0, 0) if mode == "RGBA" else (0, 0, 0)
                canvas = Image.new(mode, (target_w, target_h), bg_color)
                offset = ((target_w - out.size[0]) // 2, (target_h - out.size[1]) // 2)
                canvas.paste(out, offset)
                out = canvas
            yield Sample(id=sample.id, modality=sample.modality, content=out, metadata=sample.metadata)


class ImageTransformFlipHorizontal(ImageTransformStep):
    """Flip image horizontally (left-right).

    Input: 2d_image (PIL.Image)
    Output: 2d_image (PIL.Image)
    Arity: one_to_one
    """
    def __init__(self, name: str = "xform.image.flip_horizontal", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)

    def _run(self, samples, **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image transforms")
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            out = img.transpose(Image.FLIP_LEFT_RIGHT)
            yield Sample(id=sample.id, modality=sample.modality, content=out, metadata=sample.metadata)


class ImageTransformFlipVertical(ImageTransformStep):
    """Flip image vertically (top-bottom).

    Input: 2d_image (PIL.Image)
    Output: 2d_image (PIL.Image)
    Arity: one_to_one
    """
    def __init__(self, name: str = "xform.image.flip_vertical", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)

    def _run(self, samples, **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image transforms")
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            out = img.transpose(Image.FLIP_TOP_BOTTOM)
            yield Sample(id=sample.id, modality=sample.modality, content=out, metadata=sample.metadata)


class ImageTransformRotate(ImageTransformStep):
    """Rotate image by a fixed right angle with direction.

    Input: 2d_image (PIL.Image)
    Output: 2d_image (PIL.Image)
    Arity: one_to_one

    Args:
        degrees: One of {90, 180, 270}.
        clockwise: If True, rotate clockwise; otherwise counter-clockwise.

    Notes:
        PIL rotates counter-clockwise for positive angles. We use a negative
        angle to achieve clockwise rotation.
    """
    def __init__(self, degrees: int = 90, clockwise: bool = True, name: str = "xform.image.rotate", **common_params):
        signature = StepSignature(input_modality=Modality.IMAGE, output_modality=Modality.IMAGE, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        if degrees not in (90, 180, 270):
            raise ValueError("degrees must be one of 90, 180, 270")
        self.degrees = int(degrees)
        self.clockwise = bool(clockwise)

    def _run(self, samples, **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image transforms")
        degrees = int(params.get("degrees", self.degrees))
        clockwise = bool(params.get("clockwise", self.clockwise))
        if degrees not in (90, 180, 270):
            raise ValueError("degrees must be one of 90, 180, 270")
        angle = -degrees if clockwise else degrees
        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            out = img.rotate(angle, expand=True)
            yield Sample(id=sample.id, modality=sample.modality, content=out, metadata=sample.metadata)
