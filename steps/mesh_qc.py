from typing import Iterator
import trimesh
from ..types import Sample, Modality, Arity, Dataset
from ..step import PipelineStep, StepSignature, StepType
from ..errors import PipelineConfigError

class MeshQCIsWatertight(PipelineStep):
    """Checks if a 3D mesh is watertight and annotates the sample metadata."""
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
