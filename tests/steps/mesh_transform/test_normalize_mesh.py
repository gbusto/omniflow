import pytest
import trimesh
import numpy as np
from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.mesh_transform import MeshTransformNormalizeMesh
from pathlib import Path
import tempfile

# --- Test Cases for NormalizeMesh ---

@pytest.mark.parametrize("sample_from_mesh", ["basic", "off_center"], indirect=True)
def test_normalize_mesh(sample_from_mesh: Sample):
    """Test NormalizeMesh on a basic and an off-center/scaled mesh."""
    sample = sample_from_mesh
    mesh_type = sample.metadata["mesh_type"]

    dataset = Dataset(samples=iter([sample]))

    step = MeshTransformNormalizeMesh(scale_factor=1.0, center_to_origin=True)
    processed_dataset = step(dataset)
    processed_sample = next(processed_dataset.samples)

    # Ensure output modality is MESH
    assert processed_sample.modality == Modality.MESH
    # Ensure content is a trimesh object
    assert isinstance(processed_sample.content, trimesh.Trimesh)

    # After normalization, the centroid should be very close to origin
    assert np.allclose(processed_sample.content.centroid, [0, 0, 0], atol=1e-6)

    # After normalization, the max extent should be close to the scale_factor
    # trimesh.extents returns (max_x - min_x, max_y - min_y, max_z - min_z)
    # The maximum of these should be approximately the scale_factor
    max_dim = np.max(processed_sample.content.extents)
    assert np.isclose(max_dim, 1.0, atol=1e-6)

    # Check metadata
    assert step.name in processed_sample.metadata["transformation"]
    xform_meta = processed_sample.metadata["transformation"][step.name]
    assert "original_bounds" in xform_meta
    assert "new_bounds" in xform_meta
    assert "scale_factor_applied" in xform_meta
    # We need to compute the original max extent from the sample's content
    original_max_extent = np.max(sample.content.extents)
    if original_max_extent < 1e-6: # Handle cases of very small or degenerate meshes
        expected_scale_factor_applied = 0.0 # Or handle as error/special case
    else:
        expected_scale_factor_applied = 1.0 / original_max_extent

    assert np.isclose(xform_meta["scale_factor_applied"], expected_scale_factor_applied, atol=1e-6)


def test_normalize_mesh_from_path(sample_from_mesh: Sample):
    """Normalize step should load mesh from a file path when given a path."""
    mesh: trimesh.Trimesh = sample_from_mesh.content
    with tempfile.TemporaryDirectory(prefix="omniflow_test_") as td:
        glb_path = Path(td) / "mesh.glb"
        mesh.export(str(glb_path))

        sample_path = Sample(id="from_path", modality=Modality.MESH, content=str(glb_path))
        ds = Dataset(samples=iter([sample_path]))

        step = MeshTransformNormalizeMesh(scale_factor=1.0, center_to_origin=True)
        processed = step(ds)
        out = next(processed.samples)

        assert out.modality == Modality.MESH
        assert isinstance(out.content, trimesh.Trimesh)
        # Centroid near origin and max extent ~ 1.0 after normalization
        assert np.allclose(out.content.centroid, [0, 0, 0], atol=1e-6)
        assert np.isclose(np.max(out.content.extents), 1.0, atol=1e-6)
