import pytest
from omniflow.types import Modality, Sample, Dataset
from omniflow.steps.qc_control import GenericCleanByQC, GenericQCAssert


def _mk_samples_with_qc(flags):
    # flags: list[bool] where True means ok, False means fail
    for i, ok in enumerate(flags):
        s = Sample(id=f"s{i}", modality=Modality.IMAGE, content=None, metadata={"qc": {"tagX": {"ok": ok}}})
        yield s


def test_generic_clean_by_qc_drops_failures():
    ds = Dataset(samples=_mk_samples_with_qc([True, False, True]))
    step = GenericCleanByQC(tag="tagX", predicate=lambda r: not r.get("ok", False))
    out = list(step(ds).samples)
    assert [s.id for s in out] == ["s0", "s2"]


def test_generic_clean_by_qc_pass_through_when_tag_missing():
    # No qc tag; should pass through when recompute is None
    ds = Dataset(samples=iter([Sample(id="a", modality=Modality.IMAGE, content=None, metadata={})]))
    step = GenericCleanByQC(tag="missing", predicate=lambda r: not r.get("ok", False))
    out = list(step(ds).samples)
    assert len(out) == 1 and out[0].id == "a"


def test_generic_clean_by_qc_recompute_if_missing():
    def recompute(sample: Sample):
        return {"ok": False}
    ds = Dataset(samples=iter([Sample(id="a", modality=Modality.IMAGE, content=None, metadata={})]))
    step = GenericCleanByQC(tag="missing", predicate=lambda r: not r.get("ok", False), recompute=recompute)
    out = list(step(ds).samples)
    # Should drop due to recomputed predicate
    assert len(out) == 0


def test_generic_qc_assert_fail_on_any_raises():
    ds = Dataset(samples=_mk_samples_with_qc([True, False, True]))
    step = GenericQCAssert(tag="tagX", predicate=lambda r: not r.get("ok", False), fail_on_any=True)
    with pytest.raises(RuntimeError):
        _ = list(step(ds).samples)


def test_generic_qc_assert_max_fail_rate():
    ds = Dataset(samples=_mk_samples_with_qc([True, False, False, True]))
    # 2/4 failures = 0.5; threshold 0.4 should raise
    step = GenericQCAssert(tag="tagX", predicate=lambda r: not r.get("ok", False), fail_on_any=False, max_fail_rate=0.4)
    with pytest.raises(RuntimeError):
        _ = list(step(ds).samples)


def test_generic_qc_assert_warn_and_annotate():
    ds = Dataset(samples=_mk_samples_with_qc([True, False]))
    # warn: should not raise
    step_warn = GenericQCAssert(tag="tagX", predicate=lambda r: not r.get("ok", False), on_fail="warn")
    _ = list(step_warn(ds).samples)

    # annotate: should add summary into metadata under qc.assert
    ds2 = Dataset(samples=_mk_samples_with_qc([True, False]))
    step_annot = GenericQCAssert(tag="tagX", predicate=lambda r: not r.get("ok", False), on_fail="annotate")
    out = list(step_annot(ds2).samples)
    assert any("assert" in (s.metadata.get("qc", {})) for s in out)

