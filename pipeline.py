from typing import List
from .types import Dataset
from .step import PipelineStep, StepSignature
from .errors import PipelineConfigError

class Pipeline:
    """Chains steps with preflight checks for modality and arity."""
    def __init__(self, source: Dataset):
        self.source = source
        self.steps: List[PipelineStep] = []

    def add(self, step: PipelineStep):
        self.steps.append(step)
        return self

    def compile(self):
        """Preflight modality continuity and basic arity sanity."""
        sigs: List[StepSignature] = [s.signature for s in self.steps]
        for i in range(len(sigs) - 1):
            a, b = sigs[i], sigs[i+1]
            if a.output_modality != b.input_modality:
                raise PipelineConfigError(
                    f"Modality mismatch at step {i+1}: {a.output_modality} -> {b.input_modality}"
                )
            # Simple arity guard: prevent surprising explode-after-collapse
            if a.arity == "many_to_one" and b.arity == "one_to_many":
                raise PipelineConfigError(
                    "Arity mismatch: many_to_one followed by one_to_many requires an explicit regroup step."
                )
        return self

    def run(self) -> Dataset:
        """Execute steps sequentially over the source dataset."""
        ds = self.source
        for step in self.steps:
            ds = step(ds)
        return ds
