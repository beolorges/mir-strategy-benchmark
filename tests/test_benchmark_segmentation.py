import pytest

import mirbench.benchmark.segmentation as seg_bench
from mirbench.benchmark.segmentation import boundary_scores, run_segmentation_benchmark
from mirbench.schemas import Segment, SegmentationResult


def test_boundary_scores_perfect_match():
    gt = [Segment(start_time=0.0, end_time=10.0), Segment(start_time=12.0, end_time=22.0)]
    pred = [Segment(start_time=0.0, end_time=10.0), Segment(start_time=12.0, end_time=22.0)]
    scores = boundary_scores(gt, pred, windows=(0.5, 3.0))
    for window in ("0.5s", "3.0s"):
        assert scores[window] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_boundary_scores_small_shift_passes_wide_window_only():
    gt = [Segment(start_time=0.0, end_time=10.0)]
    pred = [Segment(start_time=0.0, end_time=11.5)]  # fronteira final deslocada 1.5s
    scores = boundary_scores(gt, pred, windows=(0.5, 3.0))
    assert scores["0.5s"]["recall"] < 1.0
    assert scores["3.0s"]["recall"] == 1.0


def test_boundary_scores_empty_prediction():
    gt = [Segment(start_time=0.0, end_time=10.0)]
    scores = boundary_scores(gt, [], windows=(0.5,))
    assert scores["0.5s"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_boundary_scores_empty_ground_truth():
    pred = [Segment(start_time=0.0, end_time=10.0)]
    scores = boundary_scores([], pred, windows=(0.5,))
    assert scores["0.5s"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def _fake_perfect_segment_item(item, method):
    """Stub de injeção: devolve o próprio ground truth como previsão (F1 perfeito)."""
    gt = item.ground_truth()
    return SegmentationResult(
        item_id=gt.item_id,
        video_file=gt.video_file,
        method=method,
        segments=[Segment(start_time=s.start_time, end_time=s.end_time) for s in gt.segments],
    )


def test_run_segmentation_benchmark_aggregates_across_items(dataset_root, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_perfect_segment_item)

    result = run_segmentation_benchmark(dataset_root, method="self_similarity")

    assert result["method"] == "self_similarity"
    assert result["items_evaluated"] == 2
    assert set(result["items"]) == {"item-a", "item-b"}
    assert result["mean"]["0.5s"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_run_segmentation_benchmark_filters_by_item_id(dataset_root, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_perfect_segment_item)

    result = run_segmentation_benchmark(
        dataset_root, method="self_similarity", item_ids=["item-a"]
    )
    assert result["items_evaluated"] == 1
    assert list(result["items"]) == ["item-a"]


def test_run_segmentation_benchmark_empty_dataset_raises(tmp_path):
    (tmp_path / "items").mkdir()
    with pytest.raises(ValueError):
        run_segmentation_benchmark(tmp_path, method="self_similarity")
