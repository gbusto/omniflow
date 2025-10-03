import pytest
from PIL import Image
from omniflow.types import Modality, Sample, Dataset
from omniflow.errors import PipelineConfigError
from omniflow.steps.image_transform import ImageTransformSetBackground, ImageTransformSetMode, ImageTransformResizeTo, ImageTransformCenterCrop, ImageTransformFlipHorizontal, ImageTransformFlipVertical, ImageTransformRotate
from omniflow.steps.image_qc import ImageQCCroppedAtEdges, ImageQCSize, ImageQCCoverage
from omniflow.steps.image_clean import ImageCleanMinResolution, ImageCleanAspectRatioRange


def test_image_steps_raise_on_wrong_modality():
    wrong = Sample(id="x", modality=Modality.MESH, content=None)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageTransformSetBackground()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageTransformSetMode(mode="RGB")(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageQCCroppedAtEdges()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageTransformResizeTo(size=8)(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageTransformCenterCrop(size=8)(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageQCSize()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageQCCoverage()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageCleanMinResolution()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageCleanAspectRatioRange()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageTransformFlipHorizontal()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageTransformFlipVertical()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(ImageTransformRotate(degrees=90)(Dataset(samples=iter([wrong]))).samples)


def test_image_transform_runtime_overrides():
    img = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    s = Sample(id="x", modality=Modality.IMAGE, content=img)
    ds = Dataset(samples=iter([s]))
    out = list(ImageTransformSetBackground(color="#0000ff")(ds, color="#00ff00").samples)
    assert out[0].content.mode == "RGB"


