import pytest
import trimesh
import numpy as np
from typing import Iterator # Explicitly import Iterator
from omniflow.types import Modality, Sample, Dataset
from omniflow.step import PipelineStep, StepSignature, StepType
from omniflow.errors import PipelineConfigError

# Import the implemented steps
from omniflow.steps.mesh_clean import MeshCleanRemoveDegenerateFaces

# --- Test Cases for PipelineStep Base Class Functionality ---

def test_pipeline_step_init():
    """Test initialization of a generic PipelineStep."""
    sig = StepSignature(Modality.MESH, Modality.MESH, "one_to_one")
    step = MeshCleanRemoveDegenerateFaces(name="test.step", test_param="value")
    assert step.name == "test.step"
    assert step.type == StepType.CLEAN
    assert step.signature == sig
    assert step.common_params["test_param"] == "value"

def test_pipeline_step_modality_mismatch_raises(basic_sphere_mesh: trimesh.Trimesh):
    """Test that a modality mismatch raises a PipelineConfigError."""
    # Create a step that expects IMAGE, but we'll provide MESH
    class BadStep(PipelineStep):
        def __init__(self):
            sig = StepSignature(Modality.IMAGE, Modality.IMAGE, "one_to_one")
            super().__init__("bad_step", StepType.CLEAN, sig)
        def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]: 
            yield from samples # Passthrough for testing

    # Instantiate BadStep inside the pytest.raises context to ensure __call__ is invoked
    sample = Sample(id="id", modality=Modality.MESH, content=basic_sphere_mesh)
    dataset = Dataset(samples=iter([sample]))

    with pytest.raises(PipelineConfigError, match="Modality mismatch"): 
        list(BadStep()(dataset).samples) # Correctly call the instantiated step

def test_pipeline_step_provenance_added(dataset_from_sample: Dataset):
    """Test that provenance information is added to metadata."""
    step = MeshCleanRemoveDegenerateFaces(test_param=123)
    processed_dataset = step(dataset_from_sample, runtime_param="abc")
    processed_sample = next(processed_dataset.samples)

    assert "provenance" in processed_sample.metadata
    provenance_entry = processed_sample.metadata["provenance"][0]
    assert provenance_entry["step"] == step.name
    assert provenance_entry["type"] == StepType.CLEAN
    assert provenance_entry["version"] == "0.1"
    assert provenance_entry["params"] == {"test_param": 123, "runtime_param": "abc"}


# --- Test Cases for RemoveDegenerateFaces ---

@pytest.mark.parametrize("sample_from_mesh", ["basic", "degenerate"], indirect=True)
def test_remove_degenerate_faces(sample_from_mesh: Sample):
    """Test RemoveDegenerateFaces on clean and corrupted meshes."""
    sample = sample_from_mesh
    mesh_type = sample.metadata["mesh_type"]

    dataset = Dataset(samples=iter([sample]))

    step = MeshCleanRemoveDegenerateFaces()
    processed_dataset = step(dataset)
    processed_sample = next(processed_dataset.samples)

    # Ensure output modality is MESH
    assert processed_sample.modality == Modality.MESH
    # Ensure content is a trimesh object
    assert isinstance(processed_sample.content, trimesh.Trimesh)
    
    # After removal, the mesh should ideally have a valid topology (e.g., no zero-area faces)
    # We removed `is_valid` as it's not a direct attribute. We rely on trimesh's internal cleaning
    # and the reduction in face count for degenerate meshes.
    assert processed_sample.content.is_empty is False

    # Check metadata
    assert step.name in processed_sample.metadata["cleaning"]
    clean_meta = processed_sample.metadata["cleaning"][step.name]
    assert "original_face_count" in clean_meta
    assert "face_count_after_clean" in clean_meta
    assert "removed_degenerate_faces" in clean_meta
    assert clean_meta["removed_degenerate_faces"] == (
        sample.content.faces.shape[0] - processed_sample.content.faces.shape[0]
    )

    # For a degenerate mesh, the face count should decrease
    if mesh_type == "degenerate":
        assert processed_sample.content.faces.shape[0] < sample.content.faces.shape[0]
    else: # Basic mesh should not change (no degenerate faces to remove)
        assert processed_sample.content.faces.shape[0] == sample.content.faces.shape[0]
