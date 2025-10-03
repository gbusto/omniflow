import pytest
from PIL import Image

from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.image_transform import (
    ImageTransformSetBackground,
    ImageTransformSetMode,
)


def _mk_rgba(size=(8, 8)):
    # Red square with transparent corners on a transparent canvas
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    for x in range(2, size[0]-2):
        for y in range(2, size[1]-2):
            img.putpixel((x, y), (255, 0, 0, 255))
    return img


def _mk_rgb(size=(8, 8), color=(10, 20, 30)):
    return Image.new("RGB", size, color)


def test_set_background_on_rgba_composites_and_returns_rgb():
    rgba = _mk_rgba()
    sample = Sample(id="img1", modality=Modality.IMAGE, content=rgba)
    ds = Dataset(samples=iter([sample]))

    step = ImageTransformSetBackground(color="#d0d0d0")
    out = list(step(ds).samples)
    assert len(out) == 1
    img = out[0].content
    assert img.mode == "RGB"
    assert img.size == rgba.size


def test_set_background_on_rgb_is_noop_except_mode_normalization():
    rgb = _mk_rgb()
    sample = Sample(id="img1", modality=Modality.IMAGE, content=rgb)
    ds = Dataset(samples=iter([sample]))

    step = ImageTransformSetBackground(color="#ffffff")
    out = list(step(ds).samples)
    img = out[0].content
    assert img.mode == "RGB"
    assert img.size == rgb.size


@pytest.mark.parametrize("target_mode", ["RGB", "RGBA"])
def test_set_mode_converts_between_common_modes(target_mode):
    start = _mk_rgba() if target_mode == "RGB" else _mk_rgb()
    sample = Sample(id="img1", modality=Modality.IMAGE, content=start)
    ds = Dataset(samples=iter([sample]))

    step = ImageTransformSetMode(mode=target_mode)
    out = list(step(ds).samples)
    img = out[0].content
    assert img.mode == target_mode
    assert img.size == start.size


