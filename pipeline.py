from typing import List, Optional, Union, Iterator, Tuple
from time import perf_counter
from .types import Dataset, Sample
from pathlib import Path
import json
from .step import PipelineStep, StepSignature
from .errors import PipelineConfigError
from itertools import islice
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

class Pipeline:
    """Chains steps with preflight checks for modality and arity.

    Execution model (v0.1):
    - Streaming by default: steps consume and yield `Sample` objects lazily.
    - Optional batching: `run(batch_size=N)` processes up to N samples at a time
      through the entire sequence of steps, then releases them before loading the
      next batch. This bounds memory while remaining sequential (no implicit
      parallelism).
    - Fanout: one-to-many steps (e.g., mesh → screenshots) expand within the
      current batch only. Downstream steps receive the expanded items and process
      them independently. Keep fanout small or batch_size modest to bound memory.
    - Representations: by convention, `3d_mesh` content is a file path (string),
      and `2d_image` content is an in-memory PIL Image. Steps open/process/close
      heavy assets as needed and avoid holding more than a batch in memory.
    - Persistence: only writer steps (e.g., `DestinationLocal`) save artifacts.
      This provides natural progress saving. Resumable, per-stage checkpoints may
      be added later as an optional feature.
    """
    def __init__(self, source: Dataset):
        self.source = source
        self.steps: List[PipelineStep] = []

    def add(self, step: PipelineStep):
        self.steps.append(step)
        return self

    def compile(self):
        """Preflight modality continuity, arity sanity, and step-specific checks."""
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
        
        # Call preflight on each step to validate dependencies, providers, etc.
        for step in self.steps:
            try:
                step.preflight()
            except Exception as e:
                raise PipelineConfigError(
                    f"Preflight check failed for step '{step.name}': {e}"
                ) from e
        
        return self

    def stream(self) -> Dataset:
        """Return a lazy Dataset stream after applying all steps (no draining).

        Advanced usage: iterate manually to control consumption.
        """
        ds = self.source
        for step in self.steps:
            ds = step(ds)
        return ds

    def run(
        self,
        summary_out_path: Optional[Union[str, Path]] = Path("./summary.json"),
        print_summary: bool = True,
        batch_size: Optional[int] = 1,
        num_workers: int = 1,
    ) -> int:
        """Execute the pipeline and drain the resulting stream.

        Returns the number of samples that flowed through the final stream.
        Triggers side effects (e.g., writers, reports) performed during iteration.

        Args:
            summary_out_path: Where to write a JSON summary (steps and totals). Set
              to None to disable writing.
            print_summary: Print a one-line summary on completion.
            batch_size: If provided, process at most this many samples at a time
              through all steps, then release them before loading the next batch.
              This reduces peak memory usage while preserving deterministic order.
            num_workers: Number of concurrent end-to-end lanes processing batches
              in parallel. Each worker processes one batch (of size `batch_size`).
              Total in-flight items is approximately `batch_size * num_workers`.
              Uses threads for portability; ideal for I/O-bound workloads.
        """
        # Helper to chunk an iterator
        def _chunked(it: Iterator[Sample], size: int) -> Iterator[List[Sample]]:
            while True:
                chunk = list(islice(it, size))
                if not chunk:
                    return
                yield chunk

        total_start = perf_counter()

        # Initialize per-step aggregated metrics
        run_steps: List[dict] = []
        for step in self.steps:
            run_steps.append({
                "step": step.name,
                "type": step.type,
                "version": getattr(step, "version", "0.1"),
                "input_modality": step.signature.input_modality.value,
                "output_modality": step.signature.output_modality.value,
                "input_count": 0,
                "output_count": 0,
                "dropped": 0,
                "duration_ms": 0,
            })

        # If no steps, just drain source to count
        if not self.steps:
            initial_count = 0
            final_count = 0
            for _ in self.source.samples:
                initial_count += 1
                final_count += 1
            duration_ms = int((perf_counter() - total_start) * 1000)
            summary = {
                "total_duration_ms": duration_ms,
                "initial_count": initial_count,
                "final_count": final_count,
                "total_dropped": 0,
            }
            meta = dict(self.source.metadata)
            meta.setdefault("run", {})["steps"] = run_steps
            meta["run"]["summary"] = summary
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

        # Batch or full-materialize execution (optionally parallel across batches)
        initial_count_total = 0
        final_count_total = 0
        meta = dict(self.source.metadata)

        if batch_size is None:
            # Full materialization per step (legacy behavior)
            current_ds = Dataset(samples=self.source.samples, metadata=meta)
            for idx, step in enumerate(self.steps):
                in_samples: List[Sample] = list(current_ds.samples)
                run_steps[idx]["input_count"] += len(in_samples)
                initial_count_total = run_steps[0]["input_count"]  # set once
                step_start = perf_counter()
                next_ds = step(Dataset(samples=iter(in_samples), metadata=current_ds.metadata))
                out_samples: List[Sample] = list(next_ds.samples)
                run_steps[idx]["output_count"] += len(out_samples)
                run_steps[idx]["dropped"] += max(0, len(in_samples) - len(out_samples))
                run_steps[idx]["duration_ms"] += int((perf_counter() - step_start) * 1000)
                current_ds = Dataset(samples=iter(out_samples), metadata=next_ds.metadata)
            final_count_total = run_steps[-1]["output_count"]
            meta = current_ds.metadata
        else:
            # Worker function to process a single batch end-to-end
            def _process_batch(batch: List[Sample]) -> Tuple[List[dict], int]:
                # return (per-step metrics list, final_count)
                per_step: List[dict] = [
                    {"input_count": 0, "output_count": 0, "dropped": 0, "duration_ms": 0}
                    for _ in self.steps
                ]
                batch_content: List[Sample] = batch
                # Use isolated metadata map per batch to avoid cross-batch races
                ds_meta = {}
                for idx, step in enumerate(self.steps):
                    per_step[idx]["input_count"] += len(batch_content)
                    step_start = perf_counter()
                    next_ds = step(Dataset(samples=iter(batch_content), metadata=ds_meta))
                    out_list: List[Sample] = list(next_ds.samples)
                    per_step[idx]["output_count"] += len(out_list)
                    per_step[idx]["dropped"] += max(0, len(batch_content) - len(out_list))
                    per_step[idx]["duration_ms"] += int((perf_counter() - step_start) * 1000)
                    ds_meta = next_ds.metadata
                    batch_content = out_list
                return per_step, len(batch_content)

            source_iter = iter(self.source.samples)
            if num_workers <= 1:
                # Sequential chunked execution
                for batch in _chunked(source_iter, batch_size):
                    initial_count_total += len(batch)
                    per_step, out_count = _process_batch(batch)
                    for idx in range(len(self.steps)):
                        run_steps[idx]["input_count"] += per_step[idx]["input_count"]
                        run_steps[idx]["output_count"] += per_step[idx]["output_count"]
                        run_steps[idx]["dropped"] += per_step[idx]["dropped"]
                        run_steps[idx]["duration_ms"] += per_step[idx]["duration_ms"]
                    final_count_total += out_count
            else:
                # Parallel across batches using threads (platform-agnostic, good for I/O-bound)
                with ThreadPoolExecutor(max_workers=int(max(1, num_workers))) as pool:
                    futures = set()
                    # Prime up to num_workers batches
                    def _submit_next() -> bool:
                        try:
                            batch = list(islice(source_iter, batch_size))
                            if not batch:
                                return False
                            nonlocal initial_count_total
                            initial_count_total += len(batch)
                            futures.add(pool.submit(_process_batch, batch))
                            return True
                        except Exception:
                            return False

                    for _ in range(num_workers):
                        if not _submit_next():
                            break

                    while futures:
                        done, _pending = wait(futures, return_when=FIRST_COMPLETED)
                        for fut in done:
                            futures.remove(fut)
                            per_step, out_count = fut.result()
                            for idx in range(len(self.steps)):
                                run_steps[idx]["input_count"] += per_step[idx]["input_count"]
                                run_steps[idx]["output_count"] += per_step[idx]["output_count"]
                                run_steps[idx]["dropped"] += per_step[idx]["dropped"]
                                run_steps[idx]["duration_ms"] += per_step[idx]["duration_ms"]
                            final_count_total += out_count
                            _submit_next()

        duration_ms = int((perf_counter() - total_start) * 1000)
        summary = {
            "total_duration_ms": duration_ms,
            "initial_count": initial_count_total,
            "final_count": final_count_total,
            "total_dropped": sum(s.get("dropped", 0) for s in run_steps),
        }
        meta.setdefault("run", {})["steps"] = run_steps
        meta["run"]["summary"] = summary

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
