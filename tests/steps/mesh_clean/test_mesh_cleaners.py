import numpy as np
import trimesh
from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.mesh_clean import (
    MeshCleanRemoveDegenerateFaces,
    MeshCleanFixNormals,
    MeshCleanRemoveDuplicateVertices,
    MeshCleanRemoveDuplicateFaces,
)


def _mk_degenerate_triangle_mesh():
    # One real triangle + one degenerate triangle with zero area (colinear points)
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],  # 0
            [1.0, 0.0, 0.0],  # 1
            [0.0, 1.0, 0.0],  # 2 (forms non-degenerate triangle 0-1-2)
            [0.0, 0.0, 0.0],  # 3 (duplicate of 0)
            [0.5, 0.0, 0.0],  # 4 (colinear with 0-1)
            [1.0, 0.0, 0.0],  # 5 (duplicate of 1)
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 1, 2],  # non-degenerate
            [3, 4, 5],  # degenerate (colinear along x-axis)
        ],
        dtype=int,
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _mk_box_with_duplicate_vertices():
    box = trimesh.creation.box(extents=(1, 1, 1))
    # Duplicate each vertex once
    v = np.vstack([box.vertices, box.vertices])
    f = box.faces.copy()
    # Faces still refer to first set of vertices; leave as-is
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def test_remove_degenerate_faces():
    mesh = _mk_degenerate_triangle_mesh()
    ds = Dataset(samples=iter([Sample(id="m", modality=Modality.MESH, content=mesh)]))
    step = MeshCleanRemoveDegenerateFaces()
    out = next(step(ds).samples)
    assert len(out.content.faces) == 1


def test_fix_normals_runs_and_preserves_topology():
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    ds = Dataset(samples=iter([Sample(id="m", modality=Modality.MESH, content=mesh)]))
    step = MeshCleanFixNormals()
    out = next(step(ds).samples)
    assert len(out.content.faces) == len(mesh.faces)
    assert len(out.content.vertices) == len(mesh.vertices)


def test_remove_duplicate_vertices_reduces_vertex_count():
    mesh = _mk_box_with_duplicate_vertices()
    ds = Dataset(samples=iter([Sample(id="m", modality=Modality.MESH, content=mesh)]))
    step = MeshCleanRemoveDuplicateVertices(epsilon=1e-9)
    out = next(step(ds).samples)
    assert len(out.content.vertices) < len(mesh.vertices)


def _mk_duplicate_face_mesh():
    # Two identical triangles; not degenerate, but duplicate faces
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 1, 2]], dtype=int)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def test_remove_duplicate_faces_reduces_face_count():
    mesh = _mk_duplicate_face_mesh()
    ds = Dataset(samples=iter([Sample(id="m", modality=Modality.MESH, content=mesh)]))
    step = MeshCleanRemoveDuplicateFaces()
    out = next(step(ds).samples)
    assert len(out.content.faces) == 1


