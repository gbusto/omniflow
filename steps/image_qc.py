from typing import Iterator, Tuple

try:
    from PIL import Image
except Exception:
    Image = None

from ..types import Sample, Modality
from ..step import PipelineStep, StepSignature, StepType


class ImageQCCroppedAtEdges(PipelineStep):
    """Detect if rendered object is cropped at image edges.

    If RGBA: treat alpha==0 as background. If RGB: treat a provided background color
    as background; by default assumes near-white (can be configured).

    Writes metadata: qc[<name>] = { 'ok': bool, 'cropped': bool, 'touching_edges': {top,bottom,left,right} }
    Does not mutate image content.
    """

    def __init__(self, name: str = "qc.image.cropped_at_edges", bg_color: Tuple[int,int,int] | None = None, **common_params):
        signature = StepSignature(
            input_modality=Modality.IMAGE,
            output_modality=Modality.IMAGE,
            arity="one_to_one",
        )
        super().__init__(name, StepType.QC, signature, **common_params)
        self.bg_color = bg_color  # None means use alpha when available

    def _run(self, samples: Iterator[Sample], **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image QC")

        cfg_bg = params.get("bg_color", self.bg_color)

        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")

            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")

            w, h = img.size
            touching = {"top": False, "bottom": False, "left": False, "right": False}

            if img.mode == "RGBA" and cfg_bg is None:
                # Use alpha channel to detect foreground touching borders
                alpha = img.split()[3]
                # Any non-zero alpha on edges indicates foreground touching
                touching["top"] = any(alpha.getpixel((x, 0)) > 0 for x in range(w))
                touching["bottom"] = any(alpha.getpixel((x, h-1)) > 0 for x in range(w))
                touching["left"] = any(alpha.getpixel((0, y)) > 0 for y in range(h))
                touching["right"] = any(alpha.getpixel((w-1, y)) > 0 for y in range(h))
            else:
                # Compare against background color with small tolerance
                bg = cfg_bg if cfg_bg is not None else (208, 208, 208)  # default to same as SetBackground default
                tol = 3
                def is_bg(px):
                    return all(abs(int(px[i]) - bg[i]) <= tol for i in range(3))
                rgb = img.convert("RGB")
                touching["top"] = any(not is_bg(rgb.getpixel((x, 0))) for x in range(w))
                touching["bottom"] = any(not is_bg(rgb.getpixel((x, h-1))) for x in range(w))
                touching["left"] = any(not is_bg(rgb.getpixel((0, y))) for y in range(h))
                touching["right"] = any(not is_bg(rgb.getpixel((w-1, y))) for y in range(h))

            cropped = any(touching.values())
            sample.metadata.setdefault("qc", {})[self.name] = {
                "ok": not cropped,
                "cropped": cropped,
                "touching_edges": touching,
                "width": w,
                "height": h,
            }

            yield Sample(id=sample.id, modality=sample.modality, content=sample.content, metadata=sample.metadata)


