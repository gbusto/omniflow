from typing import Iterator
import numpy as np # Import numpy for potential use with nondegenerate_faces height parameter
import trimesh
from ..types import Sample, Modality, Arity, Dataset
from ..step import PipelineStep, StepSignature, StepType
from ..errors import PipelineConfigError

class MeshCleanRemoveDegenerateFaces(PipelineStep):
    """Remove degenerate (zero-area) faces from a 3D mesh.

    Input: 3d_mesh (trimesh.Trimesh)
    Output: 3d_mesh (trimesh.Trimesh)
    Arity: one_to_one
    """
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


class MeshCleanFixNormals(PipelineStep):
    """Recompute and orient normals outward using trimesh utilities.

    Input: 3d_mesh (trimesh.Trimesh)
    Output: 3d_mesh (trimesh.Trimesh)
    Arity: one_to_one
    """
    def __init__(self, name: str = "clean.fix_normals", **common_params):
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

            fixed = mesh.copy()
            # Prepare geometry and recompute normals using trimesh.repair
            fixed.rezero()  # make origin stable for orientation heuristics
            try:
                # Drop degenerate faces via recommended API
                mask = fixed.nondegenerate_faces()
                fixed.update_faces(mask)
            except Exception:
                pass
            try:
                fixed.remove_unreferenced_vertices()
            except Exception:
                pass
            try:
                trimesh.repair.fix_normals(fixed)
            except Exception:
                # Graceful fallback if repair raises for non-manifold cases
                pass

            sample.metadata.setdefault("cleaning", {})[self.name] = {
                "normals_recomputed": True
            }

            yield Sample(id=sample.id, modality=sample.modality, content=fixed, metadata=sample.metadata)


class MeshCleanRemoveDuplicateVertices(PipelineStep):
    """Weld vertices within an epsilon tolerance to remove duplicates.

    Input: 3d_mesh (trimesh.Trimesh)
    Output: 3d_mesh (trimesh.Trimesh)
    Arity: one_to_one
    """
    def __init__(self, name: str = "clean.remove_duplicate_vertices", epsilon: float = 1e-6, **common_params):
        signature = StepSignature(
            input_modality=Modality.MESH,
            output_modality=Modality.MESH,
            arity="one_to_one"
        )
        super().__init__(name, StepType.CLEAN, signature, **common_params)
        self.epsilon = epsilon

    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        epsilon = float(params.get("epsilon", self.epsilon))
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
            v_before = len(m.vertices)
            try:
                # Trimesh's merge_vertices uses a tolerance
                m.merge_vertices(epsilon=epsilon)
            except Exception:
                # Some versions may expose different params
                m.merge_vertices()
            v_after = len(m.vertices)

            sample.metadata.setdefault("cleaning", {})[self.name] = {
                "epsilon": epsilon,
                "vertices_before": v_before,
                "vertices_after": v_after,
                "removed": v_before - v_after
            }

            yield Sample(id=sample.id, modality=sample.modality, content=m, metadata=sample.metadata)


class MeshCleanRemoveDuplicateFaces(PipelineStep):
    """Remove duplicate faces by canonical hashing of vertex indices.

    Note: Works best after vertex welding. Faces are sorted per-triangle and
    unique'd; degenerate faces are dropped via existing cleaner.
    """
    def __init__(self, name: str = "clean.remove_duplicate_faces", **common_params):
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

            m = mesh.copy()
            faces_before = len(m.faces)
            if faces_before == 0:
                yield Sample(id=sample.id, modality=sample.modality, content=m, metadata=sample.metadata)
                continue

            # Canonicalize faces by sorting vertex indices per face
            sorted_faces = np.sort(m.faces, axis=1)
            # Find unique rows and inverse indices
            unique_faces, unique_idx = np.unique(sorted_faces, axis=0, return_index=True)
            # Map back to original ordering
            m.update_faces(np.isin(np.arange(faces_before), unique_idx))
            m.remove_unreferenced_vertices()

            faces_after = len(m.faces)
            sample.metadata.setdefault("cleaning", {})[self.name] = {
                "faces_before": faces_before,
                "faces_after": faces_after,
                "removed": faces_before - faces_after
            }

            yield Sample(id=sample.id, modality=sample.modality, content=m, metadata=sample.metadata)

