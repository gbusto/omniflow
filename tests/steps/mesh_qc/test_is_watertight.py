import pytest
import trimesh
from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.mesh_qc import MeshQCIsWatertight

# --- Test Cases for IsWatertight ---

@pytest.mark.parametrize("sample_from_mesh", ["basic", "non_watertight"], indirect=True)
def test_is_watertight(sample_from_mesh: Sample):
    """Test IsWatertight on watertight and non-watertight meshes."""
    sample = sample_from_mesh
    mesh_type = sample.metadata["mesh_type"]

    dataset = Dataset(samples=iter([sample]))

    step = MeshQCIsWatertight()
    processed_dataset = step(dataset)
    processed_sample = next(processed_dataset.samples)

    # Ensure output modality is MESH (QC does not change modality)
    assert processed_sample.modality == Modality.MESH
    # Ensure content is a trimesh object (QC does not mutate content)
    assert isinstance(processed_sample.content, trimesh.Trimesh)
    assert processed_sample.content is sample.content # Content reference should be the same

    # Check QC result in metadata
    assert step.name in processed_sample.metadata["qc"]
    is_watertight_result = processed_sample.metadata["qc"][step.name]

    if mesh_type == "basic":
        assert is_watertight_result is True
    elif mesh_type == "non_watertight":
        assert is_watertight_result is False
