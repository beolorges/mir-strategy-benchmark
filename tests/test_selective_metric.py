"""Métrica seletiva: acerto só sobre o que ficou depois do filtro de confiança, taxa de perda e confiança média."""

import json
import sys

import pytest

import mirbench.benchmark.identification as ident_bench
import mirbench.benchmark.segmentation as seg_bench
from mirbench.benchmark.pipeline import run_pipeline_benchmark, selective_stats
from mirbench.cli.main import main
from mirbench.schemas import IdentificationResult, LabeledSegment, Segment, SegmentationResult

GT = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]  # 20-30 s sem música
PRED = [
    (0.0, 10.0, "a", 0.9),   # certo
    (10.0, 20.0, "x", 0.3),  # errado
    (20.0, 30.0, "a", 0.1),  # onde o GT não tem música
]


def stats(pred=PRED, min_confidence=None, limit=30.0):
    return selective_stats(GT, pred, 1.0, limit, min_confidence)


def test_without_threshold_everything_is_retained():
    s = stats()
    assert s["retained_frames"] == 30 and s["frames"] == 30
    assert s["selective_accuracy"] == pytest.approx(10 / 30)
    assert s["loss_rate"] == 0.0
    assert s["mean_confidence"] == pytest.approx((0.9 * 10 + 0.3 * 10 + 0.1 * 10) / 30)
    assert s["frame_accuracy"] == pytest.approx(10 / 30)
    assert s["music_coverage"] == 1.0


def test_threshold_drops_low_confidence_and_raises_accuracy():
    s = stats(min_confidence=0.2)
    assert s["retained_frames"] == 20
    assert s["selective_accuracy"] == pytest.approx(10 / 20)
    assert s["loss_rate"] == pytest.approx(10 / 30)
    assert s["mean_confidence"] == pytest.approx((0.9 * 10 + 0.3 * 10) / 20)
    # o trecho descartado cobria silêncio do GT: vira acerto na frame_accuracy
    assert s["frame_accuracy"] == pytest.approx(20 / 30)
    assert s["music_coverage"] == 1.0


def test_threshold_equal_to_confidence_keeps_the_segment():
    assert stats(min_confidence=0.3)["retained_frames"] == 20


def test_dropping_music_costs_coverage_and_frame_accuracy():
    s = stats(min_confidence=0.5)
    assert s["retained_frames"] == 10
    assert s["selective_accuracy"] == pytest.approx(1.0)
    assert s["loss_rate"] == pytest.approx(20 / 30)
    assert s["music_coverage"] == pytest.approx(10 / 20)
    assert s["frame_accuracy"] == pytest.approx(20 / 30)  # 10 certos + 10 de silêncio descartado


def test_unknown_is_dropped_only_with_a_threshold():
    pred = [(0.0, 10.0, "unknown", None), (10.0, 20.0, "b", 0.8)]
    assert stats(pred, None, 20.0)["retained_frames"] == 20
    assert stats(pred, 0.1, 20.0)["retained_frames"] == 10


def test_missing_confidence_is_kept_and_excluded_from_the_mean():
    pred = [(0.0, 10.0, "a", None), (10.0, 20.0, "b", 0.5)]
    s = stats(pred, 0.9, 20.0)
    assert s["retained_frames"] == 10 and s["selective_accuracy"] == 1.0
    assert s["mean_confidence"] is None
    s = stats(pred, 0.4, 20.0)
    assert s["retained_frames"] == 20 and s["mean_confidence"] == pytest.approx(0.5)


def test_nothing_retained_has_no_accuracy_or_confidence():
    s = stats(min_confidence=0.99)
    assert s["retained_frames"] == 0 and s["loss_rate"] == 1.0
    assert s["selective_accuracy"] is None and s["mean_confidence"] is None


# ── integração com run_pipeline_benchmark e CLI ───────────────────────────────

def _split_segmenter(item, method, limit=None):
    gt = item.ground_truth()
    return SegmentationResult(
        item_id=gt.item_id, video_file=gt.video_file, method=method,
        segments=[Segment(start_time=0.0, end_time=5.0), Segment(start_time=5.0, end_time=10.0)],
    )


def _two_confidence_identifier(item, method, limit=None, source_separation="none", segmentation=None):
    gt = item.ground_truth()
    first, second = segmentation.segments
    return IdentificationResult(
        item_id=gt.item_id, video_file=gt.video_file, method=method,
        segments=[
            LabeledSegment(start_time=first.start_time, end_time=first.end_time, file="track_0001.wav", confidence=0.9),
            LabeledSegment(start_time=second.start_time, end_time=second.end_time, file="outra.wav", confidence=0.2),
        ],
    )


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _split_segmenter)
    monkeypatch.setattr(ident_bench, "identify_item", _two_confidence_identifier)


def test_pipeline_selective_reports_the_three_values(dataset_root, fakes):
    r = run_pipeline_benchmark(
        dataset_root, seg_method="gated_grid", id_method="nmfp", metric="selective", min_confidence=0.5,
    )
    assert r["metric"] == "selective" and r["min_confidence"] == 0.5
    assert r["mean_selective_accuracy"] == pytest.approx(1.0)
    assert r["mean_loss_rate"] == pytest.approx(0.5)
    assert r["mean_confidence"] == pytest.approx(0.9)
    assert r["pooled_selective_accuracy"] == pytest.approx(1.0)
    assert r["mean_frame_accuracy"] == pytest.approx(0.5)  # frame_accuracy do pipeline com o filtro
    item = r["items"]["item-a"]
    assert item["selective_accuracy"] == pytest.approx(1.0) and item["loss_rate"] == pytest.approx(0.5)


def test_pipeline_selective_without_threshold_keeps_everything(dataset_root, fakes):
    r = run_pipeline_benchmark(dataset_root, seg_method="gated_grid", id_method="nmfp", metric="selective")
    assert r["min_confidence"] is None
    assert r["mean_loss_rate"] == 0.0
    assert r["mean_selective_accuracy"] == pytest.approx(0.5)
    assert r["mean_confidence"] == pytest.approx(0.55)


def test_pipeline_selective_cache_is_threshold_aware(dataset_root, tmp_path, fakes, monkeypatch):
    from mirbench.benchmark import save_benchmark

    calls = []

    def spy(*a, **k):
        calls.append(1)
        return _two_confidence_identifier(*a, **k)

    monkeypatch.setattr(ident_bench, "identify_item", spy)
    cache = tmp_path / "sel.json"
    kw = dict(seg_method="gated_grid", id_method="nmfp", metric="selective", cache_path=cache)
    save_benchmark(run_pipeline_benchmark(dataset_root, min_confidence=0.5, **kw), cache)
    n = len(calls)
    run_pipeline_benchmark(dataset_root, min_confidence=0.5, **kw)
    assert len(calls) == n
    run_pipeline_benchmark(dataset_root, min_confidence=0.1, **kw)
    assert len(calls) > n


def test_pipeline_selective_detail_goes_to_its_own_file(dataset_root, tmp_path, fakes):
    run_pipeline_benchmark(
        dataset_root, seg_method="gated_grid", id_method="nmfp", metric="selective",
        min_confidence=0.5, runs_dir=tmp_path,
    )
    assert (tmp_path / "gated_grid_nmfp_selective.json").exists()
    assert not (tmp_path / "gated_grid_nmfp.json").exists()


def test_min_confidence_still_rejected_with_frame_metric(dataset_root):
    with pytest.raises(ValueError):
        run_pipeline_benchmark(dataset_root, seg_method="energy", id_method="chroma", metric="frame", min_confidence=0.1)


def test_cli_selective(dataset_root, tmp_path, fakes, monkeypatch, capsys):
    out = tmp_path / "sel.json"
    monkeypatch.setattr(sys, "argv", [
        "mirbench", "bench-pipeline", "--dataset", str(dataset_root), "--seg-method", "gated_grid",
        "--id-method", "nmfp", "--metric", "selective", "--min-confidence", "0.5", "-o", str(out),
    ])
    main()
    payload = json.loads(out.read_text())
    assert payload["mean_selective_accuracy"] == pytest.approx(1.0)
    text = capsys.readouterr().out
    assert "selective_accuracy=1.0" in text and "loss_rate=0.5" in text and "mean_confidence=0.9" in text


def test_readme_table_lists_selective_apart_from_frame(tmp_path):
    from mirbench.benchmark.report import build_pipeline_table

    (tmp_path / "bench_pipeline_g_n.json").write_text(json.dumps({
        "seg_method": "g", "id_method": "n", "metric": "frame", "mean_frame_accuracy": 0.7, "items": {}}))
    (tmp_path / "bench_pipeline_g_n_selective.json").write_text(json.dumps({
        "seg_method": "g", "id_method": "n", "metric": "selective", "min_confidence": 0.35,
        "mean_selective_accuracy": 0.8, "mean_loss_rate": 0.3, "mean_confidence": 0.6,
        "pooled_selective_accuracy": 0.79, "mean_frame_accuracy": 0.6, "items": {}}))
    text = build_pipeline_table(tmp_path)
    assert "selective_accuracy" in text and "0.8" in text and "0.35" in text
    frame_part = text.split("**selective_accuracy**")[0]
    assert frame_part.count("| `g` |") == 1  # a linha da seletiva não entra na tabela de frame
