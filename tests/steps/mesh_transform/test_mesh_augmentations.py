import trimesh
from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.mesh_transform import MeshTransformRotate, MeshTransformUniformScale


def _mk_unit_box():
    return trimesh.creation.box(extents=(1.0, 1.0, 1.0))


def test_mesh_rotate_changes_vertices():
    mesh = _mk_unit_box()
    ds = Dataset(samples=iter([Sample(id="m", modality=Modality.MESH, content=mesh)]))
    step = MeshTransformRotate(axis="z", degrees=90)
    out = next(step(ds).samples)
    assert (out.content.vertices != mesh.vertices).any()


def test_mesh_uniform_scale_changes_bounds():
    mesh = _mk_unit_box()
    ds = Dataset(samples=iter([Sample(id="m", modality=Modality.MESH, content=mesh)]))
    step = MeshTransformUniformScale(factor=2.0)
    out = next(step(ds).samples)
    assert (out.content.extents > mesh.extents).all()
