from dataclasses import dataclass
from typing import Iterator, Dict, Any
from .types import Sample, Dataset, Modality, Arity
from .errors import PipelineConfigError

@dataclass(frozen=True)
class StepSignature:
    """Contract for a step's I/O and cardinality."""
    input_modality: Modality
    output_modality: Modality
    arity: Arity  # "one_to_one" | "one_to_many" | "many_to_one"

class StepType:
    TRANSFORM = "transform"
    CLEAN = "clean"
    QC = "qc"
    LABEL = "label"

class PipelineStep:
    """
    Base class for all steps (transform/clean/qc/label).
    Subclasses implement `_run` to yield new Samples. QC should not mutate content.
    """
    name: str
    type: str
    signature: StepSignature
    version: str = "0.1"

    def __init__(self, name: str, step_type: str, signature: StepSignature, **common_params):
        self.name = name
        self.type = step_type
        self.signature = signature
        self.common_params = common_params

    def preflight(self) -> None:
        """Validate that step can run (check dependencies, providers, etc.).
        
        Called during Pipeline.compile() to fail fast before execution.
        Subclasses can override to add specific validation.
        
        Raises:
            RuntimeError: If step cannot run (missing dependencies, invalid config, etc.)
        """
        pass  # Default: no checks

    def __call__(self, ds: Dataset, **params) -> Dataset:
        """Execute the step over a dataset stream with merged parameters."""
        eff = {**self.common_params, **params}
        def _validated_samples():
            for sample in ds.samples:
                if sample.modality != self.signature.input_modality:
                    raise PipelineConfigError(
                        f"Modality mismatch: expected {self.signature.input_modality.value}, got {sample.modality.value} in {self.name}"
                    )
                yield sample
        def _gen():
            for out in self._run(_validated_samples(), **eff):
                out.metadata.setdefault("provenance", []).append(
                    {"step": self.name, "type": self.type, "version": self.version, "params": eff}
                )
                yield out
        return Dataset(samples=_gen(), metadata=ds.metadata)

    def _run(self, samples: Iterator[Sample], **params) -> Iterator[Sample]:
        """Subclasses must implement the streaming transformation."""
        raise NotImplementedError
