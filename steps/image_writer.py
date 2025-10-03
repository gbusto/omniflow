from typing import Iterator, Callable
from pathlib import Path

try:
    from PIL import Image
except Exception:
    Image = None

from ..types import Sample, Modality
from ..step import PipelineStep, StepSignature, StepType


class ImageWriterFolder(PipelineStep):
    """Write 2D images to a folder.

    Args:
        out_dir (str | Path): Destination folder.
        filename_func (Callable[[Sample], str] | None): Optional function to name files.
            Defaults to "{sample.id}.png".
    """

    def __init__(self, out_dir: str | Path, filename_func: Callable[[Sample], str] | None = None, name: str = "writer.image_folder", **common_params):
        signature = StepSignature(
            input_modality=Modality.IMAGE,
            output_modality=Modality.IMAGE,
            arity="one_to_one",
        )
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.out_dir = Path(out_dir)
        self.filename_func = filename_func

    def _run(self, samples: Iterator[Sample], **params):
        if Image is None:
            raise RuntimeError("Pillow is required for image writing")
        out_dir = Path(params.get("out_dir", self.out_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        filename_func = params.get("filename_func", self.filename_func)

        for sample in samples:
            if sample.modality != Modality.IMAGE:
                raise ValueError(f"Expected 2d_image, got {sample.modality.value}")
            img = sample.content
            if not isinstance(img, Image.Image):
                raise ValueError(f"Expected PIL.Image, got {type(img)}")
            fname = (filename_func(sample) if filename_func else f"{sample.id}.png")
            img.save(str(out_dir / fname))
            yield sample


