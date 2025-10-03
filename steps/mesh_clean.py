from typing import Iterator
import trimesh
import numpy as np # Import numpy for potential use with nondegenerate_faces height parameter
from ..types import Sample, Modality, Arity, Dataset
from ..step import PipelineStep, StepSignature, StepType
from ..errors import PipelineConfigError

class MeshCleanRemoveDegenerateFaces(PipelineStep):
    """Removes degenerate (zero-area) faces from a 3D mesh."""
    def __init__(self, name: str = "clean.remove_degenerate_faces", **common_params):
        signature = StepSignature(
            input_modality=Modality.MESH,
            output_modality=Modality.MESH,
            arity="one_to_one"
        )
        super().__init__(name, StepType.CLEAN, signature, **common_params)

    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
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
            
            # Store original face count for QC/metadata
            original_face_count = len(mesh.faces)
            
            cleaned_mesh = mesh.copy()
            
            # Correct way to remove degenerate faces in trimesh (using non-deprecated method)
            # `nondegenerate_faces()` returns a boolean mask for valid faces
            face_mask = cleaned_mesh.nondegenerate_faces()
            cleaned_mesh.update_faces(face_mask)

            # Update metadata with cleaning info
            face_count_after_clean = len(cleaned_mesh.faces)
            removed_count = original_face_count - face_count_after_clean
            sample.metadata.setdefault("cleaning", {})[self.name] = {
                "original_face_count": original_face_count,
                "face_count_after_clean": face_count_after_clean,
                "removed_degenerate_faces": removed_count
            }
            
            yield Sample(
                id=sample.id,
                modality=sample.modality,
                content=cleaned_mesh,
                metadata=sample.metadata
            )
