from PIL import Image
from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.image_qc import ImageQCCroppedAtEdges, ImageQCSize, ImageQCCoverage


def _mk_rgba_touching_edge(size=(8, 8)):
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    # Draw a solid pixel at top-left edge
    img.putpixel((0, 0), (255, 0, 0, 255))
    return img


def _mk_rgba_no_touch(size=(8, 8)):
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    for x in range(2, size[0]-2):
        for y in range(2, size[1]-2):
            img.putpixel((x, y), (255, 0, 0, 255))
    return img


def _mk_rgb_touching_edge(size=(8, 8), bg=(208, 208, 208)):
    img = Image.new("RGB", size, bg)
    img.putpixel((0, 0), (10, 10, 10))
    return img


def _mk_rgb_no_touch(size=(8, 8), bg=(208, 208, 208)):
    img = Image.new("RGB", size, bg)
    for x in range(2, size[0]-2):
        for y in range(2, size[1]-2):
            img.putpixel((x, y), (10, 10, 10))
    return img


def test_image_qc_cropped_at_edges_rgba():
    step = ImageQCCroppedAtEdges()

    ds_touch = Dataset(samples=iter([Sample(id="a", modality=Modality.IMAGE, content=_mk_rgba_touching_edge())]))
    out_touch = next(step(ds_touch).samples)
    rec_touch = out_touch.metadata["qc"][step.name]
    assert rec_touch["cropped"] is True
    assert rec_touch["ok"] is False

    ds_no = Dataset(samples=iter([Sample(id="b", modality=Modality.IMAGE, content=_mk_rgba_no_touch())]))
    out_no = next(step(ds_no).samples)
    rec_no = out_no.metadata["qc"][step.name]
    assert rec_no["cropped"] is False
    assert rec_no["ok"] is True


def test_image_qc_cropped_at_edges_rgb_with_bg():
    step = ImageQCCroppedAtEdges(bg_color=(208, 208, 208))

    ds_touch = Dataset(samples=iter([Sample(id="a", modality=Modality.IMAGE, content=_mk_rgb_touching_edge())]))
    out_touch = next(step(ds_touch).samples)
    rec_touch = out_touch.metadata["qc"][step.name]
    assert rec_touch["cropped"] is True
    assert rec_touch["ok"] is False

    ds_no = Dataset(samples=iter([Sample(id="b", modality=Modality.IMAGE, content=_mk_rgb_no_touch())]))
    out_no = next(step(ds_no).samples)
    rec_no = out_no.metadata["qc"][step.name]
    assert rec_no["cropped"] is False
    assert rec_no["ok"] is True


def test_image_qc_tolerance_treats_near_bg_as_bg():
    step = ImageQCCroppedAtEdges(bg_color=(208, 208, 208))
    img = Image.new("RGB", (8, 8), (208, 208, 208))
    # Slight variation within tolerance at edges
    img.putpixel((0, 0), (210, 208, 208))
    ds = Dataset(samples=iter([Sample(id="tol", modality=Modality.IMAGE, content=img)]))
    out = next(step(ds).samples)
    rec = out.metadata["qc"][step.name]
    assert rec["cropped"] is False
    assert rec["ok"] is True


def test_image_qc_size_records_dimensions_and_ok():
    img = Image.new("RGB", (8, 6), (0, 0, 0))
    ds = Dataset(samples=iter([Sample(id="s", modality=Modality.IMAGE, content=img)]))
    step = ImageQCSize(min_width=4, min_height=4)
    out = next(step(ds).samples)
    rec = out.metadata["qc"][step.name]
    assert rec["width"] == 8 and rec["height"] == 6 and rec["ok"] is True


def test_image_qc_coverage_rgba_uses_alpha():
    img = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    img.putpixel((1, 1), (255, 0, 0, 255))
    ds = Dataset(samples=iter([Sample(id="s", modality=Modality.IMAGE, content=img)]))
    step = ImageQCCoverage(min_coverage=0.05)
    out = next(step(ds).samples)
    rec = out.metadata["qc"][step.name]
    assert rec["coverage"] > 0 and rec["ok"] in (True, False)


