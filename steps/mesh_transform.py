from typing import Iterator
import trimesh
from ..types import Sample, Modality, Arity, Dataset
from ..step import PipelineStep, StepSignature, StepType
from ..errors import PipelineConfigError

class NormalizeMesh(PipelineStep):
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
            if not isinstance(mesh, trimesh.Trimesh):
                raise PipelineConfigError(
                    f"Expected content to be trimesh.Trimesh, got {type(mesh)} for {self.name}"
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
