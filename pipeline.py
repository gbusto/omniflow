from typing import List, Optional, Union
from time import perf_counter
from .types import Dataset, Sample
from pathlib import Path
import json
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

    def stream(self) -> Dataset:
        """Return a lazy Dataset stream after applying all steps (no draining).

        Advanced usage: iterate manually to control consumption.
        """
        ds = self.source
        for step in self.steps:
            ds = step(ds)
        return ds

    def run(self, summary_out_path: Optional[Union[str, Path]] = Path("./summary.json"), print_summary: bool = True) -> int:
        """Execute the pipeline and drain the resulting stream.

        Returns the number of samples that flowed through the final stream.
        Triggers side effects (e.g., writers, reports) performed during iteration.
        """
        # Instrumented, step-by-step execution to gather run metrics
        run_steps = []
        total_start = perf_counter()

        # Seed with source dataset
        current_ds = Dataset(samples=self.source.samples, metadata=dict(self.source.metadata))

        for step in self.steps:
            step_info = {
                "step": step.name,
                "type": step.type,
                "version": getattr(step, "version", "0.1"),
                "input_modality": step.signature.input_modality.value,
                "output_modality": step.signature.output_modality.value,
            }

            # Materialize inputs for this step to count and to feed deterministically
            step_start = perf_counter()
            in_samples: List[Sample] = list(current_ds.samples)
            step_info["input_count"] = len(in_samples)

            # Execute this step and drain outputs to drive side effects (writers/reports)
            next_ds = step(Dataset(samples=iter(in_samples), metadata=current_ds.metadata))
            out_samples: List[Sample] = list(next_ds.samples)
            step_info["output_count"] = len(out_samples)
            step_info["dropped"] = max(0, step_info["input_count"] - step_info["output_count"])
            step_info["duration_ms"] = int((perf_counter() - step_start) * 1000)
            run_steps.append(step_info)

            # Prepare dataset for next step
            current_ds = Dataset(samples=iter(out_samples), metadata=next_ds.metadata)

        duration_ms = int((perf_counter() - total_start) * 1000)
        summary = {
            "total_duration_ms": duration_ms,
            "initial_count": run_steps[0]["input_count"] if run_steps else 0,
            "final_count": run_steps[-1]["output_count"] if run_steps else 0,
            "total_dropped": sum(s.get("dropped", 0) for s in run_steps),
        }
        current_ds.metadata.setdefault("run", {})["steps"] = run_steps
        current_ds.metadata["run"]["summary"] = summary

        # Auto-write summary if requested
        if summary_out_path is not None:
            p = Path(summary_out_path)
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"steps": run_steps, "summary": summary}, indent=2))
            except Exception:
                pass
        if print_summary:
            print(f"Pipeline summary: final={summary['final_count']}, dropped={summary['total_dropped']}, duration_ms={summary['total_duration_ms']}")

        return summary["final_count"]

    # Backwards-compat alias (will be removed later)
    def execute(self) -> int:
        return self.run()
