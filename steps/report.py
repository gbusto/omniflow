from typing import Iterator, Optional, Dict, Any
from collections import defaultdict
from pathlib import Path
import json

from ..types import Sample, Modality
from ..step import PipelineStep, StepSignature, StepType


class PipelineReportSummary(PipelineStep):
    """Aggregate a lightweight summary over the stream and optionally write JSON.

    - Counts total samples
    - For each QC tag in metadata["qc"], counts ok/fail (using record['ok'] when present)
    - Prints a compact summary by default and/or writes to out_path
    """

    def __init__(self, out_path: str | Path | None = None, print_summary: bool = True, name: str = "report.summary", **common_params):
        signature = StepSignature(
            input_modality=Modality.IMAGE,
            output_modality=Modality.IMAGE,
            arity="one_to_one",
        )
        super().__init__(name, StepType.QC, signature, **common_params)
        self.out_path = Path(out_path) if out_path else None
        self.print_summary = print_summary

    def _run(self, samples: Iterator[Sample], **params):
        out_path = params.get("out_path", self.out_path)
        if isinstance(out_path, str):
            out_path = Path(out_path)
        print_summary = params.get("print_summary", self.print_summary)

        total = 0
        qc_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"ok": 0, "fail": 0})

        for sample in samples:
            total += 1
            qc = sample.metadata.get("qc", {})
            for tag, record in qc.items():
                if isinstance(record, dict):
                    ok = bool(record.get("ok"))
                    if ok:
                        qc_counts[tag]["ok"] += 1
                    else:
                        qc_counts[tag]["fail"] += 1
            yield sample

        # Include pipeline run metrics if present on dataset metadata
        run_meta = params.get("run_meta")
        if run_meta is None:
            # try to sniff from last seen sample (not perfect, but practical)
            try:
                last_sample = sample  # type: ignore[name-defined]
                ds_meta = last_sample.metadata  # per-sample view
                run_meta = ds_meta.get("run")
            except Exception:
                run_meta = None

        summary = {
            "total": total,
            "qc": qc_counts,
            "run": run_meta,
        }

        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2))
        if print_summary:
            print(f"Summary: total={total}")
            for tag, counts in qc_counts.items():
                print(f" - {tag}: ok={counts['ok']} fail={counts['fail']}")


