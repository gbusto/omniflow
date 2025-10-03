from typing import Iterator
import math
import numpy as np
import trimesh
from ..types import Sample, Modality, Arity, Dataset
from ..step import PipelineStep, StepSignature, StepType
from ..errors import PipelineConfigError

class MeshQCIsWatertight(PipelineStep):
    """Check if a 3D mesh is watertight and annotate sample metadata.

    Input: 3d_mesh (trimesh.Trimesh)
    Output: 3d_mesh (trimesh.Trimesh)
    Arity: one_to_one
    """
    def __init__(self, name: str = "qc.mesh.is_watertight", **common_params):
        signature = StepSignature(
            input_modality=Modality.MESH,
            output_modality=Modality.MESH,
            arity="one_to_one"
        )
        super().__init__(name, StepType.QC, signature, **common_params)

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
            
            # Perform the QC check
            is_watertight_result = mesh.is_watertight
            
            # Annotate metadata (QC steps should not mutate content, only add metadata)
            sample.metadata.setdefault("qc", {})[self.name] = is_watertight_result
            
            yield Sample(
                id=sample.id,
                modality=sample.modality,
                content=sample.content, # Important: QC does not mutate content
                metadata=sample.metadata
            )


class MeshQCTriangleCount(PipelineStep):
    """Compute triangle/vertex counts and record them under QC metadata.

    Input: 3d_mesh (trimesh.Trimesh)
    Output: 3d_mesh (trimesh.Trimesh)
    Arity: one_to_one

    Optional thresholds can set an ``ok`` flag:
      - ``min_faces``, ``max_faces``
      - ``min_vertices``, ``max_vertices``
    """
    def __init__(
        self,
        name: str = "qc.mesh.triangle_count",
        min_faces: int | None = None,
        max_faces: int | None = None,
        min_vertices: int | None = None,
        max_vertices: int | None = None,
        **common_params
    ):
        signature = StepSignature(
            input_modality=Modality.MESH,
            output_modality=Modality.MESH,
            arity="one_to_one"
        )
        super().__init__(name, StepType.QC, signature, **common_params)
        self.min_faces = min_faces
        self.max_faces = max_faces
        self.min_vertices = min_vertices
        self.max_vertices = max_vertices

    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        min_faces = params.get("min_faces", self.min_faces)
        max_faces = params.get("max_faces", self.max_faces)
        min_vertices = params.get("min_vertices", self.min_vertices)
        max_vertices = params.get("max_vertices", self.max_vertices)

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

            faces = int(len(mesh.faces))
            vertices = int(len(mesh.vertices))

            ok = True
            if min_faces is not None and faces < min_faces:
                ok = False
            if max_faces is not None and faces > max_faces:
                ok = False
            if min_vertices is not None and vertices < min_vertices:
                ok = False
            if max_vertices is not None and vertices > max_vertices:
                ok = False

            sample.metadata.setdefault("qc", {})[self.name] = {
                "faces": faces,
                "vertices": vertices,
                "ok": ok
            }

            yield Sample(
                id=sample.id,
                modality=sample.modality,
                content=sample.content,
                metadata=sample.metadata
            )


class MeshQCBoundingBox(PipelineStep):
    """Compute AABB metrics: extents (x,y,z), diagonal length, and center.

    Input: 3d_mesh (trimesh.Trimesh)
    Output: 3d_mesh (trimesh.Trimesh)
    Arity: one_to_one

    Optional thresholds can set ``ok``:
      - ``min_diagonal``, ``max_diagonal`` (floats)
      - ``min_extent``, ``max_extent`` (per-axis 3-tuple floats)
    """
    def __init__(
        self,
        name: str = "qc.mesh.bounding_box",
        min_diagonal: float | None = None,
        max_diagonal: float | None = None,
        min_extent: tuple[float, float, float] | None = None,
        max_extent: tuple[float, float, float] | None = None,
        **common_params
    ):
        signature = StepSignature(
            input_modality=Modality.MESH,
            output_modality=Modality.MESH,
            arity="one_to_one"
        )
        super().__init__(name, StepType.QC, signature, **common_params)
        self.min_diagonal = min_diagonal
        self.max_diagonal = max_diagonal
        self.min_extent = min_extent
        self.max_extent = max_extent

    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        min_diagonal = params.get("min_diagonal", self.min_diagonal)
        max_diagonal = params.get("max_diagonal", self.max_diagonal)
        min_extent = params.get("min_extent", self.min_extent)
        max_extent = params.get("max_extent", self.max_extent)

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

            bounds = mesh.bounds  # shape (2,3)
            # extents are max-min per axis
            extents = (bounds[1] - bounds[0]).astype(float)
            diagonal = float(np.linalg.norm(extents))
            center = ((bounds[1] + bounds[0]) / 2.0).astype(float)

            ok = True
            if min_diagonal is not None and diagonal < float(min_diagonal):
                ok = False
            if max_diagonal is not None and diagonal > float(max_diagonal):
                ok = False
            if min_extent is not None:
                for i in range(3):
                    if extents[i] < float(min_extent[i]):
                        ok = False
                        break
            if max_extent is not None:
                for i in range(3):
                    if extents[i] > float(max_extent[i]):
                        ok = False
                        break

            sample.metadata.setdefault("qc", {})[self.name] = {
                "extents": extents.tolist(),
                "diagonal": diagonal,
                "center": center.tolist(),
                "ok": ok
            }

            yield Sample(
                id=sample.id,
                modality=sample.modality,
                content=sample.content,
                metadata=sample.metadata
            )
