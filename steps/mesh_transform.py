from typing import Iterator
import os
import trimesh
from ..types import Sample, Modality
from ..step import PipelineStep, StepSignature, StepType
from ..errors import PipelineConfigError
from ..provider_registry import provider_registry

class MeshTransformNormalizeMesh(PipelineStep):
    """Centers and scales a 3D mesh to fit within a unit sphere or box."""
    def __init__(
        self, 
        name: str = "xform.normalize_mesh", 
        scale_factor: float = 1.0, 
        center_to_origin: bool = True,
        **common_params
    ):
        signature = StepSignature(
            input_modality=Modality.MESH,
            output_modality=Modality.MESH,
            arity="one_to_one"
        )
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.scale_factor = scale_factor
        self.center_to_origin = center_to_origin

    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        # Merge instance-level parameters with run-time parameters
        effective_scale_factor = params.get("scale_factor", self.scale_factor)
        effective_center_to_origin = params.get("center_to_origin", self.center_to_origin)

        for sample in samples:
            if sample.modality != Modality.MESH:
                raise PipelineConfigError(
                    f"Expected input modality {Modality.MESH.value}, got {sample.modality.value} for {self.name}"
                )
            
            mesh = sample.content
            # Accept file path or Trimesh; load if path-like
            if isinstance(mesh, (str, os.PathLike)):
                try:
                    loaded = trimesh.load(os.fspath(mesh), force="mesh")
                except Exception as e:
                    raise PipelineConfigError(
                        f"Failed to load mesh from path for {self.name}: {mesh}"
                    ) from e
                if not isinstance(loaded, trimesh.Trimesh):
                    raise PipelineConfigError(
                        f"Loaded object is not Trimesh for {self.name}: {type(loaded)}"
                    )
                mesh = loaded
            elif not isinstance(mesh, trimesh.Trimesh):
                raise PipelineConfigError(
                    f"Expected content to be trimesh.Trimesh or path, got {type(mesh)} for {self.name}"
                )
            
            transformed_mesh = mesh.copy()

            # Center the mesh
            if effective_center_to_origin:
                transformed_mesh.apply_translation(-transformed_mesh.centroid)

            # Scale the mesh to unit bounds (max extent is 1.0 or custom scale_factor)
            # trimesh.bounds provides the (min, max) for each axis
            # extent is max_val - min_val
            current_extents = transformed_mesh.extents
            max_dimension = max(current_extents)

            scale = 0.0
            if max_dimension > 1e-6: # Avoid division by zero for degenerate meshes
                scale = effective_scale_factor / max_dimension
                transformed_mesh.apply_scale(scale)
            
            sample.metadata.setdefault("transformation", {})[self.name] = {
                "original_bounds": mesh.bounds.tolist(),
                "new_bounds": transformed_mesh.bounds.tolist(),
                "scale_factor_applied": scale
            }
            
            yield Sample(
                id=sample.id,
                modality=sample.modality,
                content=transformed_mesh,
                metadata=sample.metadata
            )


class MeshTransformRotate(PipelineStep):
    """Rotate a mesh around an axis by degrees.

    Args:
        axis: one of "x", "y", "z"
        degrees: rotation angle in degrees (counter-clockwise, right-hand rule)
    """
    def __init__(self, axis: str = "y", degrees: float = 90.0, name: str = "xform.mesh.rotate", **common_params):
        signature = StepSignature(input_modality=Modality.MESH, output_modality=Modality.MESH, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.axis = axis
        self.degrees = float(degrees)

    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        axis = params.get("axis", self.axis)
        degrees = float(params.get("degrees", self.degrees))
        for sample in samples:
            if sample.modality != Modality.MESH:
                raise PipelineConfigError(
                    f"Expected input modality {Modality.MESH.value}, got {sample.modality.value} for {self.name}"
                )
            mesh = sample.content
            if not isinstance(mesh, trimesh.Trimesh):
                raise PipelineConfigError(
                    f"Expected content to be trimesh.Trimesh, got {type(mesh)} for {self.name}"
                )
            m = mesh.copy()
            radians = float(degrees) * 3.141592653589793 / 180.0
            if axis.lower() == "x":
                mat = trimesh.transformations.rotation_matrix(radians, [1, 0, 0])
            elif axis.lower() == "y":
                mat = trimesh.transformations.rotation_matrix(radians, [0, 1, 0])
            elif axis.lower() == "z":
                mat = trimesh.transformations.rotation_matrix(radians, [0, 0, 1])
            else:
                raise PipelineConfigError("axis must be one of 'x','y','z'")
            m.apply_transform(mat)
            yield Sample(id=sample.id, modality=sample.modality, content=m, metadata=sample.metadata)


class MeshTransformUniformScale(PipelineStep):
    """Uniformly scale mesh by a factor.

    Args:
        factor: scale factor (e.g., 1.2)
    """
    def __init__(self, factor: float = 1.0, name: str = "xform.mesh.uniform_scale", **common_params):
        signature = StepSignature(input_modality=Modality.MESH, output_modality=Modality.MESH, arity="one_to_one")
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.factor = float(factor)

    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        factor = float(params.get("factor", self.factor))
        for sample in samples:
            if sample.modality != Modality.MESH:
                raise PipelineConfigError(
                    f"Expected input modality {Modality.MESH.value}, got {sample.modality.value} for {self.name}"
                )
            mesh = sample.content
            if not isinstance(mesh, trimesh.Trimesh):
                raise PipelineConfigError(
                    f"Expected content to be trimesh.Trimesh, got {type(mesh)} for {self.name}"
                )
            m = mesh.copy()
            m.apply_scale(factor)
            yield Sample(id=sample.id, modality=sample.modality, content=m, metadata=sample.metadata)

class MeshScreenshots(PipelineStep):
    """Render off-screen screenshots of a 3D mesh using a render provider.

    Input Modality: 3d_mesh
    Output Modality: 2d_image
    Arity: one_to_many

    Args:
        provider: Rendering backend alias (e.g., "blender")
        elevation: Camera elevation in degrees (single value or list)
        azimuth: Camera azimuth in degrees (single value or list)
        fov: Camera field of view in degrees
        size: Output square size in pixels
        bg: Background color (hex) or None for transparent
        
    Example:
        >>> MeshScreenshots(
        ...     provider="blender",
        ...     elevation=[0, 15, 30],
        ...     azimuth=[0, 45, 90, 135, 180, 225, 270, 315],
        ...     fov=35,
        ...     size=512
        ... )
    """
    def __init__(
        self,
        provider: str = "blender",
        elevation = 15.0,
        azimuth = 0.0,
        fov: float = 35.0,
        size: int = 512,
        bg: str | None = None,
        concurrency: int | None = None,
        name: str = "xform.mesh.screenshots",
        **common_params
    ):
        signature = StepSignature(
            input_modality=Modality.MESH,
            output_modality=Modality.IMAGE,
            arity="one_to_many",
        )
        super().__init__(name, StepType.TRANSFORM, signature, **common_params)
        self.provider_alias = provider
        self.elevation = elevation
        self.azimuth = azimuth
        self.fov = fov
        self.size = size
        self.bg = bg
        self.concurrency = concurrency
        self._provider = None  # Cached provider instance
    
    def preflight(self) -> None:
        """Validate mesh render provider is available and can run."""
        try:
            self._provider = provider_registry.get(kind="mesh_render", alias=self.provider_alias)
            self._provider.preflight()
        except Exception as e:
            available = provider_registry.list(kind="mesh_render")
            raise RuntimeError(
                f"Mesh render provider '{self.provider_alias}' failed preflight. "
                f"Available providers: {available}. Error: {e}"
            ) from e

    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        # Merge instance-level parameters with run-time overrides
        provider_alias = params.get("provider", self.provider_alias)
        elevation = params.get("elevation", self.elevation)
        azimuth = params.get("azimuth", self.azimuth)
        fov = params.get("fov", self.fov)
        size = params.get("size", self.size)
        bg = params.get("bg", self.bg)
        verbose = params.get("verbose", False)

        # Get provider (use cached if alias hasn't changed)
        if self._provider is None or provider_alias != self.provider_alias:
            self._provider = provider_registry.get(kind="mesh_render", alias=provider_alias)

        # Normalize and broadcast views
        if isinstance(elevation, (int, float)):
            elevation = [float(elevation)]
        else:
            elevation = [float(e) for e in elevation]
        if isinstance(azimuth, (int, float)):
            azimuth = [float(azimuth)]
        else:
            azimuth = [float(a) for a in azimuth]
        if len(elevation) != len(azimuth):
            if len(elevation) == 1:
                elevation = elevation * len(azimuth)
            elif len(azimuth) == 1:
                azimuth = azimuth * len(elevation)
            else:
                raise PipelineConfigError("elevation and azimuth must be the same length or broadcastable")
        views = list(zip(elevation, azimuth))

        # Strict streaming: process one sample at a time to align with pipeline semantics
        for sample in samples:
            if sample.modality != Modality.MESH:
                raise PipelineConfigError(
                    f"Expected input modality {Modality.MESH.value}, got {sample.modality.value} for {self.name}"
                )

            images = self._provider.render(sample.content, views, fov, size, bg, verbose=verbose)
            for idx, (image_id, image_obj) in enumerate(images):
                meta = dict(sample.metadata)
                meta.setdefault("parent", {})["id"] = sample.id
                meta.setdefault("view", {})["provider"] = provider_alias
                meta["view"].update({
                    "elevation": views[idx][0],
                    "azimuth": views[idx][1],
                    "fov": fov,
                    "size": size,
                    "bg": bg,
                })

                yield Sample(
                    id=f"{sample.id}_{idx:02d}",
                    modality=Modality.IMAGE,
                    content=image_obj,
                    metadata=meta,
                )
