from PIL import Image
from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.image_clean import ImageCleanMinResolution, ImageCleanAspectRatioRange


def test_min_resolution_drops_small_images():
    small = Image.new("RGB", (8, 8), (0, 0, 0))
    big = Image.new("RGB", (16, 16), (0, 0, 0))
    ds = Dataset(samples=iter([
        Sample(id="s", modality=Modality.IMAGE, content=small),
        Sample(id="b", modality=Modality.IMAGE, content=big),
    ]))
    out = list(ImageCleanMinResolution(min_width=12, min_height=12)(ds).samples)
    ids = [s.id for s in out]
    assert "s" not in ids and "b" in ids


def test_aspect_ratio_range_keeps_within_bounds():
    wide = Image.new("RGB", (20, 10), (0, 0, 0))  # ratio 2.0
    tall = Image.new("RGB", (10, 20), (0, 0, 0))  # ratio 0.5
    bad = Image.new("RGB", (40, 10), (0, 0, 0))   # ratio 4.0
    ds = Dataset(samples=iter([
        Sample(id="wide", modality=Modality.IMAGE, content=wide),
        Sample(id="tall", modality=Modality.IMAGE, content=tall),
        Sample(id="bad", modality=Modality.IMAGE, content=bad),
    ]))
    out = list(ImageCleanAspectRatioRange(min_ratio=0.5, max_ratio=2.0)(ds).samples)
    ids = [s.id for s in out]
    assert "wide" in ids and "tall" in ids and "bad" not in ids


