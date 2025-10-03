from pathlib import Path
from PIL import Image

from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.image_writer import ImageWriterFolder
import pytest


def test_image_writer_folder_writes(tmp_path):
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    sample = Sample(id="img1", modality=Modality.IMAGE, content=img)
    ds = Dataset(samples=iter([sample]))

    out_dir = tmp_path / "out"
    step = ImageWriterFolder(out_dir=out_dir)
    _ = list(step(ds).samples)  # draining triggers write

    assert (out_dir / "img1.png").exists()


def test_image_writer_folder_custom_filename(tmp_path):
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    sample = Sample(id="imgX", modality=Modality.IMAGE, content=img)
    ds = Dataset(samples=iter([sample]))

    def fname(s: Sample) -> str:
        return f"prefix_{s.id}.png"

    out_dir = tmp_path / "out"
    step = ImageWriterFolder(out_dir=out_dir, filename_func=fname)
    _ = list(step(ds).samples)

    assert (out_dir / "prefix_imgX.png").exists()


def test_image_writer_folder_raises_on_non_image(tmp_path):
    # Content is not a PIL.Image
    sample = Sample(id="bad", modality=Modality.IMAGE, content="not an image")
    ds = Dataset(samples=iter([sample]))
    step = ImageWriterFolder(out_dir=tmp_path)
    with pytest.raises(ValueError):
        _ = list(step(ds).samples)


def test_image_writer_preserves_metadata_provenance(tmp_path):
    from omniflow.step import StepType
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    sample = Sample(id="img1", modality=Modality.IMAGE, content=img, metadata={"provenance": []})
    ds = Dataset(samples=iter([sample]))
    step = ImageWriterFolder(out_dir=tmp_path)
    out = list(step(ds).samples)
    assert out[0].metadata.get("provenance") is not None


