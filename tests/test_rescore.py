"""Repontuação a partir das predições gravadas: mesmo resultado do benchmark, sem reclassificar."""

import json
import sys

import pytest

import mirbench.benchmark.identification as ident_bench
import mirbench.benchmark.segmentation as seg_bench
from mirbench.benchmark.identification import run_identification_benchmark
from mirbench.benchmark.pipeline import run_pipeline_benchmark
from mirbench.benchmark.rescore import (
    StaleDetailError,
    rescore_identification,
    rescore_pipeline,
)
from mirbench.cli.main import main
from mirbench.dataset import load_dataset
from mirbench.schemas import IdentificationResult, LabeledSegment, Segment, SegmentationResult


def _split_segmenter(item, method, limit=None):
    gt = item.ground_truth()
    return SegmentationResult(
        item_id=gt.item_id, video_file=gt.video_file, method=method,
        segments=[Segment(start_time=0.0, end_time=5.0), Segment(start_time=5.0, end_time=10.0)],
    )


def _identifier(item, method, limit=None, source_separation="none", segmentation=None):
    gt = item.ground_truth()
    segs = segmentation.segments if segmentation is not None else gt.segments
    labels = ["track_0001.wav", "outra.wav"] + ["outra.wav"] * 10
    confs = [0.9, 0.2] + [0.5] * 10
    return IdentificationResult(
        item_id=gt.item_id, video_file=gt.video_file, method=method,
        segments=[LabeledSegment(start_time=s.start_time, end_time=s.end_time, file=labels[i], confidence=confs[i]) for i, s in enumerate(segs)],
    )


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _split_segmenter)
    monkeypatch.setattr(ident_bench, "identify_item", _identifier)


def _gt_by_item(dataset_root):
    return {i.item_id: i.ground_truth().segments for i in load_dataset(dataset_root)}


def _relabel(dataset_root, item_id, new_file):
    path = dataset_root / "items" / item_id / "ground_truth.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["segments"][0]["file"] = new_file
    path.write_text(json.dumps(data), encoding="utf-8")


# ── identificação ─────────────────────────────────────────────────────────────

def test_identification_rescore_matches_a_fresh_run(dataset_root, fakes, tmp_path):
    runs = tmp_path / "runs"
    fresh = run_identification_benchmark(dataset_root, "chroma", runs_dir=runs)
    detail = json.loads((runs / "bench_identification_chroma.json").read_text())["items"]
    new_detail, results = rescore_identification(detail, _gt_by_item(dataset_root))
    assert results == fresh["items"]
    assert new_detail == detail


def test_identification_rescore_follows_a_corrected_label(dataset_root, fakes, tmp_path):
    runs = tmp_path / "runs"
    run_identification_benchmark(dataset_root, "chroma", runs_dir=runs)
    detail = json.loads((runs / "bench_identification_chroma.json").read_text())["items"]
    assert detail["item-a"]["segment_accuracy"] == 1.0
    _relabel(dataset_root, "item-a", "zzz.wav")  # o GT passa a divergir da predição
    new_detail, results = rescore_identification(detail, _gt_by_item(dataset_root))
    assert results["item-a"]["segment_accuracy"] == 0.0 and new_detail["item-a"]["segments"][0]["correct"] is False
    assert new_detail["item-a"]["segments"][0]["gt"] == "zzz.wav"
    assert results["item-b"]["segment_accuracy"] == detail["item-b"]["segment_accuracy"]


def test_identification_rescore_rejects_changed_boundaries(dataset_root, fakes, tmp_path):
    runs = tmp_path / "runs"
    run_identification_benchmark(dataset_root, "chroma", runs_dir=runs)
    detail = json.loads((runs / "bench_identification_chroma.json").read_text())["items"]
    path = dataset_root / "items" / "item-a" / "ground_truth.json"
    data = json.loads(path.read_text())
    data["segments"][0]["end_time"] = 9.0
    path.write_text(json.dumps(data))
    with pytest.raises(StaleDetailError, match="item-a"):
        rescore_identification(detail, _gt_by_item(dataset_root))


def test_identification_rescore_drops_items_outside_the_dataset(dataset_root, fakes, tmp_path):
    runs = tmp_path / "runs"
    run_identification_benchmark(dataset_root, "chroma", runs_dir=runs)
    detail = json.loads((runs / "bench_identification_chroma.json").read_text())["items"]
    gt = _gt_by_item(dataset_root)
    gt.pop("item-b")
    new_detail, results = rescore_identification(detail, gt)
    assert set(new_detail) == set(results) == {"item-a"}


# ── pipeline ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("metric,threshold", [("frame", None), ("majority", None), ("majority", 0.5), ("selective", None), ("selective", 0.5)])
def test_pipeline_rescore_matches_a_fresh_run(dataset_root, fakes, tmp_path, metric, threshold):
    runs = tmp_path / "runs"
    run_pipeline_benchmark(dataset_root, "gated_grid", "nmfp", runs_dir=runs)
    fresh = run_pipeline_benchmark(dataset_root, "gated_grid", "nmfp", metric=metric, min_confidence=threshold)
    detail = json.loads((runs / "gated_grid_nmfp.json").read_text())["items"]
    got = rescore_pipeline(detail, _gt_by_item(dataset_root), seg_method="gated_grid", id_method="nmfp", metric=metric, min_confidence=threshold)
    assert got == fresh


def test_pipeline_rescore_follows_a_corrected_label(dataset_root, fakes, tmp_path):
    runs = tmp_path / "runs"
    before = run_pipeline_benchmark(dataset_root, "gated_grid", "nmfp", runs_dir=runs)
    detail = json.loads((runs / "gated_grid_nmfp.json").read_text())["items"]
    _relabel(dataset_root, "item-a", "track_0001.wav")
    got = rescore_pipeline(detail, _gt_by_item(dataset_root), seg_method="gated_grid", id_method="nmfp")
    assert got["items"]["item-a"]["frame_accuracy"] == before["items"]["item-a"]["frame_accuracy"] == pytest.approx(0.5)
    _relabel(dataset_root, "item-a", "zzz.wav")
    got = rescore_pipeline(detail, _gt_by_item(dataset_root), seg_method="gated_grid", id_method="nmfp")
    assert got["items"]["item-a"]["frame_accuracy"] == 0.0


def test_pipeline_rescore_rejects_a_different_effective_limit(dataset_root, fakes, tmp_path):
    runs = tmp_path / "runs"
    run_pipeline_benchmark(dataset_root, "gated_grid", "nmfp", runs_dir=runs)
    detail = json.loads((runs / "gated_grid_nmfp.json").read_text())["items"]
    path = dataset_root / "items" / "item-a" / "ground_truth.json"
    data = json.loads(path.read_text())
    data["segments"][0]["end_time"] = 8.0
    path.write_text(json.dumps(data))
    with pytest.raises(StaleDetailError, match="item-a"):
        rescore_pipeline(detail, _gt_by_item(dataset_root), seg_method="gated_grid", id_method="nmfp")


def test_pipeline_rescore_ignores_items_outside_the_dataset(dataset_root, fakes, tmp_path):
    runs = tmp_path / "runs"
    run_pipeline_benchmark(dataset_root, "gated_grid", "nmfp", runs_dir=runs)
    detail = json.loads((runs / "gated_grid_nmfp.json").read_text())["items"]
    gt = _gt_by_item(dataset_root)
    gt.pop("item-b")
    got = rescore_pipeline(detail, gt, seg_method="gated_grid", id_method="nmfp")
    assert set(got["items"]) == {"item-a"} and got["items_evaluated"] == 1


# ── CLI ───────────────────────────────────────────────────────────────────────

def test_cli_rescore_rewrites_results_from_the_stored_predictions(dataset_root, fakes, tmp_path, monkeypatch):
    runs, results = tmp_path / "runs", tmp_path / "results"
    results.mkdir()
    out_id = results / "bench_identification_chroma.json"
    out_pipe = results / "bench_pipeline_gated_grid_nmfp.json"
    out_sel = results / "bench_pipeline_gated_grid_nmfp_selective.json"
    from mirbench.benchmark import save_benchmark

    save_benchmark(run_identification_benchmark(dataset_root, "chroma", runs_dir=runs), out_id)
    save_benchmark(run_pipeline_benchmark(dataset_root, "gated_grid", "nmfp", runs_dir=runs), out_pipe)
    save_benchmark(run_pipeline_benchmark(dataset_root, "gated_grid", "nmfp", metric="selective", min_confidence=0.5), out_sel)
    _relabel(dataset_root, "item-a", "zzz.wav")
    monkeypatch.setattr(sys, "argv", ["mirbench", "rescore", "--dataset", str(dataset_root), "--runs-dir", str(runs), "--results-dir", str(results)])
    main()
    assert json.loads(out_id.read_text())["items"]["item-a"]["segment_accuracy"] == 0.0
    assert json.loads(out_pipe.read_text())["items"]["item-a"]["frame_accuracy"] == 0.0
    sel = json.loads(out_sel.read_text())
    assert sel["metric"] == "selective" and sel["min_confidence"] == 0.5
    stored = json.loads((runs / "bench_identification_chroma.json").read_text())["items"]["item-a"]["segments"][0]
    assert stored["gt"] == "zzz.wav"


def test_cli_rescore_fails_before_writing_when_the_detail_is_stale(dataset_root, fakes, tmp_path, monkeypatch):
    runs, results = tmp_path / "runs", tmp_path / "results"
    results.mkdir()
    run_identification_benchmark(dataset_root, "chroma", runs_dir=runs)
    before = (runs / "bench_identification_chroma.json").read_text()
    path = dataset_root / "items" / "item-a" / "ground_truth.json"
    data = json.loads(path.read_text())
    data["segments"][0]["end_time"] = 9.0
    path.write_text(json.dumps(data))
    monkeypatch.setattr(sys, "argv", ["mirbench", "rescore", "--dataset", str(dataset_root), "--runs-dir", str(runs), "--results-dir", str(results)])
    with pytest.raises(SystemExit):
        main()
    assert (runs / "bench_identification_chroma.json").read_text() == before


def test_cli_rescore_leaves_other_source_separations_untouched(dataset_root, fakes, tmp_path, monkeypatch):
    runs, results = tmp_path / "runs", tmp_path / "results"
    results.mkdir()
    run_identification_benchmark(dataset_root, "chroma", runs_dir=runs, source_separation="cinematic")
    cin = runs / "bench_identification_chroma_cinematic.json"
    before = cin.read_text()
    path = dataset_root / "items" / "item-a" / "ground_truth.json"
    data = json.loads(path.read_text())
    data["segments"][0]["end_time"] = 9.0  # deixaria o detalhe obsoleto
    path.write_text(json.dumps(data))
    monkeypatch.setattr(sys, "argv", ["mirbench", "rescore", "--dataset", str(dataset_root), "--runs-dir", str(runs), "--results-dir", str(results)])
    main()  # o padrão (--source-separation none) ignora o detalhe cinematic
    assert cin.read_text() == before
