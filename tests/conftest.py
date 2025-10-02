import pytest
import trimesh
import numpy as np
from ..types import Sample, Modality, Dataset
from typing import Iterator

@pytest.fixture
def basic_sphere_mesh() -> trimesh.Trimesh:
    """A simple, watertight sphere mesh for testing."""
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    # Ensure consistent initial state (e.g., origin centered)
    mesh.apply_translation(-mesh.centroid)
    return mesh

@pytest.fixture
def corrupted_degenerate_mesh(basic_sphere_mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Corrupts a mesh by adding a degenerate face."""
    mesh = basic_sphere_mesh.copy()
    
    # Add a degenerate face: a triangle with zero area (e.g., all vertices are collinear or identical)
    # We'll pick three vertices that are very close or identical.
    # For simplicity, let's duplicate an existing face's vertices but slightly perturb one
    if len(mesh.faces) > 0:
        face_idx = 0
        v0_idx, v1_idx, v2_idx = mesh.faces[face_idx]
        v0 = mesh.vertices[v0_idx]
        v1 = mesh.vertices[v1_idx]
        # Create a new vertex very close to v0 to make a degenerate face
        degenerate_v_idx = len(mesh.vertices)
        mesh.vertices = np.vstack([mesh.vertices, v0 + np.array([1e-9, 0, 0])])
        
        # Add a new face using v0, v1, and the new degenerate_v_idx
        # This will create a face that is very thin or zero-area
        mesh.faces = np.vstack([mesh.faces, [v0_idx, v1_idx, degenerate_v_idx]])
    
    return mesh

@pytest.fixture
def off_center_mesh(basic_sphere_mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Corrupts a mesh by moving it away from the origin and scaling."""
    mesh = basic_sphere_mesh.copy()
    mesh.apply_translation(np.array([10.0, -5.0, 20.0])) # Move it significantly
    mesh.apply_scale(5.0) # Scale it up
    return mesh

@pytest.fixture
def non_watertight_mesh(basic_sphere_mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Corrupts a mesh by removing a face to make it non-watertight."""
    mesh = basic_sphere_mesh.copy()
    if len(mesh.faces) > 0:
        # Remove a face to create a hole
        mesh.faces = mesh.faces[1:]
    return mesh

# Updated sample_from_mesh to be a parameterized fixture itself
@pytest.fixture(params=["basic", "degenerate", "off_center", "non_watertight"])
def sample_from_mesh(request, basic_sphere_mesh, corrupted_degenerate_mesh, off_center_mesh, non_watertight_mesh) -> Sample:
    """Fixture to create a Sample object from various mesh fixtures."""
    mesh_type = request.param
    mesh = None
    if mesh_type == "basic":
        mesh = basic_sphere_mesh
    elif mesh_type == "degenerate":
        mesh = corrupted_degenerate_mesh
    elif mesh_type == "off_center":
        mesh = off_center_mesh
    elif mesh_type == "non_watertight":
        mesh = non_watertight_mesh
    else:
        raise ValueError(f"Unknown mesh fixture type: {mesh_type}")
    
    return Sample(id=f"test_mesh_id_{mesh_type}", modality=Modality.MESH, content=mesh, metadata={"mesh_type": mesh_type})

@pytest.fixture
def dataset_from_sample(sample_from_mesh: Sample) -> Dataset:
    """Fixture to create a Dataset from a single Sample."""
    return Dataset(samples=iter([sample_from_mesh]))
