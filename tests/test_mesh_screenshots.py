import os
import pytest

from PIL import Image
import trimesh

from omniflow.types import Sample, Dataset, Modality
from omniflow.steps.mesh_transform import MeshScreenshots
from omniflow.provider_registry import provider_registry, ProviderBase
from omniflow.errors import PipelineConfigError


class _FakeProvider(ProviderBase):
    """Fake mesh render provider for testing."""
    
    def __init__(self):
        super().__init__(alias="fake", kind="mesh_render", capabilities={"render"})

    def render(self, mesh, views, fov_degrees, size_px, bg, verbose=False):
        images = []
        for i, _ in enumerate(views):
            img = Image.new("RGB", (size_px, size_px), (123, 123, 123))
            images.append((f"view{i}", img))
        return images


def _register_fake():
    try:
        provider_registry.register(_FakeProvider())
    except ValueError:
        # already registered
        pass


def test_mesh_screenshots_basic_and_broadcast(tmp_path):
    _register_fake()

    samples = [
        Sample(id="m1", modality=Modality.MESH, content=str(tmp_path / "m1.glb")),
        Sample(id="m2", modality=Modality.MESH, content=str(tmp_path / "m2.glb")),
    ]
    ds = Dataset(samples=iter(samples))

    # elevation single value, azimuth multiple → broadcast
    step = MeshScreenshots(provider="fake", elevation=15, azimuth=[0, 45], fov=35, size=32, bg=None)
    out_ds = step(ds)
    out_samples = list(out_ds.samples)

    # 2 meshes × 2 views = 4 images
    assert len(out_samples) == 4
    # IDs are suffixed and metadata view is present
    for s in out_samples:
        assert s.modality == Modality.IMAGE
        assert "view" in s.metadata
        assert "provider" in s.metadata["view"]


def test_mesh_screenshots_concurrency(tmp_path):
    _register_fake()
    samples = [
        Sample(id=f"m{i}", modality=Modality.MESH, content=str(tmp_path / f"m{i}.glb"))
        for i in range(4)
    ]
    ds = Dataset(samples=iter(samples))
    step = MeshScreenshots(provider="fake", elevation=[15], azimuth=[0, 45, 90], fov=35, size=16, bg=None, concurrency=2)
    out_samples = list(step(ds).samples)
    # 4 meshes × 3 views
    assert len(out_samples) == 12


def test_mesh_screenshots_mismatch_raises(tmp_path):
    _register_fake()
    samples = [Sample(id="m1", modality=Modality.MESH, content=str(tmp_path / "m1.glb"))]
    ds = Dataset(samples=iter(samples))
    # elevation len=2, azimuth len=3 -> mismatch, should raise
    step = MeshScreenshots(provider="fake", elevation=[15, 30], azimuth=[0, 45, 90], fov=35, size=16, bg=None)
    with pytest.raises(PipelineConfigError):
        _ = list(step(ds).samples)


def test_mesh_screenshots_verbose_flag(tmp_path):
    _register_fake()
    samples = [Sample(id="m1", modality=Modality.MESH, content=str(tmp_path / "m1.glb"))]
    ds = Dataset(samples=iter(samples))
    step = MeshScreenshots(provider="fake", elevation=[15], azimuth=[0], fov=35, size=16, bg=None)
    out = list(step(ds, verbose=True).samples)
    assert len(out) == 1


def test_mesh_screenshots_accepts_trimesh():
    _register_fake()
    # Create a simple in-memory mesh
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    ds = Dataset(samples=iter([Sample(id="m1", modality=Modality.MESH, content=mesh)]))
    step = MeshScreenshots(provider="fake", elevation=[15], azimuth=[0], fov=35, size=16, bg=None)
    outs = list(step(ds).samples)
    assert len(outs) == 1
    assert outs[0].modality == Modality.IMAGE


def test_mesh_screenshots_unknown_provider_raises(tmp_path):
    samples = [Sample(id="m1", modality=Modality.MESH, content=str(tmp_path / "m1.glb"))]
    ds = Dataset(samples=iter(samples))
    step = MeshScreenshots(provider="unknown", elevation=[15], azimuth=[0], fov=35, size=16, bg=None)
    with pytest.raises(ValueError):
        _ = list(step(ds).samples)


def test_mesh_screenshots_view_metadata_fields(tmp_path):
    _register_fake()
    samples = [Sample(id="m1", modality=Modality.MESH, content=str(tmp_path / "m1.glb"))]
    ds = Dataset(samples=iter(samples))
    step = MeshScreenshots(provider="fake", elevation=[15], azimuth=[0, 45], fov=35, size=16, bg=None)
    outs = list(step(ds).samples)
    for s in outs:
        v = s.metadata.get("view", {})
        assert set(["elevation", "azimuth", "fov", "size", "bg", "provider"]).issubset(v.keys())


@pytest.mark.skipif(
    os.environ.get("BLENDER_PATH") is None or not os.path.exists("omniflow/tests/assets/sample.glb"),
    reason="Blender not available or sample GLB missing",
)
def test_mesh_screenshots_blender_integration():
    # Minimal integration: ensure Blender provider returns images for real GLB
    glb = "omniflow/tests/assets/sample.glb"
    ds = Dataset(samples=iter([Sample(id="sample", modality=Modality.MESH, content=glb)]))
    step = MeshScreenshots(provider="blender", elevation=[15], azimuth=[0, 45], fov=35, size=64, bg=None)
    outs = list(step(ds).samples)
    assert len(outs) == 2
    for s in outs:
        assert s.modality == Modality.IMAGE
        assert hasattr(s.content, "size")  # PIL.Image


