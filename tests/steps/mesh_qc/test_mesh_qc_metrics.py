import trimesh
from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.mesh_qc import MeshQCTriangleCount, MeshQCBoundingBox


def _mk_unit_box():
    return trimesh.creation.box(extents=(1.0, 1.0, 1.0))


def test_triangle_count_records_metrics_and_ok_flag():
    mesh = _mk_unit_box()
    ds = Dataset(samples=iter([Sample(id="m", modality=Modality.MESH, content=mesh)]))
    step = MeshQCTriangleCount(min_faces=10, max_faces=10000)
    out = next(step(ds).samples)
    rec = out.metadata["qc"][step.name]
    assert rec["faces"] == len(mesh.faces)
    assert rec["vertices"] == len(mesh.vertices)
    assert rec["ok"] is True


def test_bounding_box_records_metrics_and_ok_flag():
    mesh = _mk_unit_box()
    ds = Dataset(samples=iter([Sample(id="m", modality=Modality.MESH, content=mesh)]))
    step = MeshQCBoundingBox(min_diagonal=0.5, max_diagonal=10.0)
    out = next(step(ds).samples)
    rec = out.metadata["qc"][step.name]
    assert rec["ok"] is True
    assert len(rec["extents"]) == 3
    assert rec["diagonal"] > 0
    assert len(rec["center"]) == 3


