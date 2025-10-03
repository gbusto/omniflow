from typing import Callable, Iterator, Optional

from ..types import Sample, Modality
from ..step import PipelineStep, StepSignature, StepType


class GenericCleanByQC(PipelineStep):
    """Drop samples based on QC metadata produced earlier.

    Args:
        tag (str): QC tag/key to read from sample.metadata["qc"].
        predicate (Callable[[dict], bool]): Given qc_dict[tag], return True to DROP sample.
        recompute: Optional[Callable[[Sample], dict]]: If tag missing and recompute provided, call to compute qc dict.
    """

    def __init__(self, tag: str, predicate: Callable[[dict], bool], recompute: Optional[Callable[[Sample], dict]] = None, name: str = "clean.by_qc", **common_params):
        signature = StepSignature(
            input_modality=Modality.IMAGE,  # Modality-agnostic: use same in/out modality
            output_modality=Modality.IMAGE,
            arity="one_to_one",
        )
        super().__init__(name, StepType.CLEAN, signature, **common_params)
        self.tag = tag
        self.predicate = predicate
        self.recompute = recompute

    def _run(self, samples: Iterator[Sample], **params):
        tag = params.get("tag", self.tag)
        predicate = params.get("predicate", self.predicate)
        recompute = params.get("recompute", self.recompute)

        for sample in samples:
            qc = sample.metadata.setdefault("qc", {})
            record = qc.get(tag)
            if record is None and recompute is not None:
                record = recompute(sample)
                qc[tag] = record
            if record is not None and predicate(record):
                # drop sample
                continue
            yield sample


class GenericQCAssert(PipelineStep):
    """Assert on QC metadata aggregated over the stream.

    Args:
        tag (str): QC tag/key to read from sample.metadata["qc"].
        fail_on_any (bool): If True, fail if any sample violates `predicate`.
        max_fail_rate (Optional[float]): If provided, fail if (fails/total) > max_fail_rate.
        predicate (Callable[[dict], bool]): Given qc_dict[tag], return True when sample is considered "failed".
        on_fail (str): "raise" (default), "warn", or "annotate".
    """

    def __init__(self, tag: str, predicate: Callable[[dict], bool], fail_on_any: bool = True, max_fail_rate: Optional[float] = None, on_fail: str = "raise", name: str = "qc.assert", **common_params):
        signature = StepSignature(
            input_modality=Modality.IMAGE,
            output_modality=Modality.IMAGE,
            arity="one_to_one",
        )
        super().__init__(name, StepType.QC, signature, **common_params)
        self.tag = tag
        self.predicate = predicate
        self.fail_on_any = fail_on_any
        self.max_fail_rate = max_fail_rate
        self.on_fail = on_fail

    def _run(self, samples: Iterator[Sample], **params):
        tag = params.get("tag", self.tag)
        predicate = params.get("predicate", self.predicate)
        fail_on_any = params.get("fail_on_any", self.fail_on_any)
        max_fail_rate = params.get("max_fail_rate", self.max_fail_rate)
        on_fail = params.get("on_fail", self.on_fail)

        total = 0
        fails = 0
        buffered = []

        for sample in samples:
            total += 1
            buffered.append(sample)
            qc = sample.metadata.get("qc", {})
            record = qc.get(tag)
            if record is not None and predicate(record):
                fails += 1

        # Decide
        should_fail = False
        if fail_on_any and fails > 0:
            should_fail = True
        if max_fail_rate is not None and total > 0:
            rate = fails / total
            if rate > max_fail_rate:
                should_fail = True

        summary = {"total": total, "fails": fails, "tag": tag}

        if should_fail and on_fail == "raise":
            raise RuntimeError(f"QC assertion failed: {summary}")
        elif should_fail and on_fail == "warn":
            print(f"[WARN] QC assertion failed: {summary}")
        elif should_fail and on_fail == "annotate":
            for s in buffered:
                s.metadata.setdefault("qc", {}).setdefault("assert", []).append(summary)

        # Pass through unchanged
        for s in buffered:
            yield s


