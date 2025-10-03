import pytest
import trimesh

from omniflow.types import Modality, Sample, Dataset
from omniflow.errors import PipelineConfigError
from omniflow.steps.mesh_transform import MeshTransformNormalizeMesh, MeshScreenshots, MeshTransformRotate, MeshTransformUniformScale
from omniflow.steps.mesh_qc import MeshQCIsWatertight, MeshQCTriangleCount, MeshQCBoundingBox
from omniflow.steps.mesh_clean import MeshCleanRemoveDegenerateFaces, MeshCleanFixNormals, MeshCleanRemoveDuplicateVertices, MeshCleanRemoveDuplicateFaces


def test_mesh_steps_raise_on_wrong_modality():
    wrong = Sample(id="x", modality=Modality.IMAGE, content=None)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshTransformNormalizeMesh()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshQCIsWatertight()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshCleanRemoveDegenerateFaces()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshTransformRotate()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshTransformUniformScale()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshQCTriangleCount()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshQCBoundingBox()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshCleanFixNormals()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshCleanRemoveDuplicateVertices()(Dataset(samples=iter([wrong]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshCleanRemoveDuplicateFaces()(Dataset(samples=iter([wrong]))).samples)


def test_mesh_steps_raise_on_wrong_content():
    bad = Sample(id="x", modality=Modality.MESH, content="not a trimesh")
    with pytest.raises(PipelineConfigError):
        _ = list(MeshTransformNormalizeMesh()(Dataset(samples=iter([bad]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshQCIsWatertight()(Dataset(samples=iter([bad]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshCleanRemoveDegenerateFaces()(Dataset(samples=iter([bad]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshTransformRotate()(Dataset(samples=iter([bad]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshTransformUniformScale()(Dataset(samples=iter([bad]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshQCTriangleCount()(Dataset(samples=iter([bad]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshQCBoundingBox()(Dataset(samples=iter([bad]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshCleanFixNormals()(Dataset(samples=iter([bad]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshCleanRemoveDuplicateVertices()(Dataset(samples=iter([bad]))).samples)
    with pytest.raises(PipelineConfigError):
        _ = list(MeshCleanRemoveDuplicateFaces()(Dataset(samples=iter([bad]))).samples)


