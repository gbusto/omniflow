import pytest
from PIL import Image

from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.image_transform import (
    ImageTransformSetBackground,
    ImageTransformSetMode,
    ImageTransformResizeTo,
    ImageTransformCenterCrop,
    ImageTransformFlipHorizontal,
    ImageTransformFlipVertical,
    ImageTransformRotate,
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


def test_resize_to_square_direct():
    img = _mk_rgb(size=(8, 12))
    s = Sample(id="x", modality=Modality.IMAGE, content=img)
    ds = Dataset(samples=iter([s]))
    out = list(ImageTransformResizeTo(size=10, keep_aspect=False)(ds).samples)
    assert out[0].content.size == (10, 10)


def test_resize_to_letterbox_keep_aspect():
    img = _mk_rgb(size=(8, 16))
    s = Sample(id="x", modality=Modality.IMAGE, content=img)
    ds = Dataset(samples=iter([s]))
    out = list(ImageTransformResizeTo(size=(10, 10), keep_aspect=True)(ds).samples)
    assert out[0].content.size == (10, 10)


def test_center_crop_to_square():
    img = _mk_rgb(size=(12, 8))
    s = Sample(id="x", modality=Modality.IMAGE, content=img)
    ds = Dataset(samples=iter([s]))
    out = list(ImageTransformCenterCrop(size=6)(ds).samples)
    assert out[0].content.size == (6, 6)


def test_flip_and_rotate_keep_dimensions_for_squares():
    img = _mk_rgb(size=(8, 8))
    s = Sample(id="x", modality=Modality.IMAGE, content=img)
    ds = Dataset(samples=iter([s]))
    out_h = list(ImageTransformFlipHorizontal()(ds).samples)[0].content
    out_v = list(ImageTransformFlipVertical()(Dataset(samples=iter([s]))).samples)[0].content
    out_r = list(ImageTransformRotate(degrees=180)(Dataset(samples=iter([s]))).samples)[0].content
    assert out_h.size == (8, 8)
    assert out_v.size == (8, 8)
    assert out_r.size == (8, 8)


