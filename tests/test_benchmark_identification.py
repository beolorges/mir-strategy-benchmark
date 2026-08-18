import json

import pytest

import mirbench.benchmark.identification as ident_bench
from mirbench.benchmark.identification import compute_segment_accuracy, run_identification_benchmark
from mirbench.schemas import IdentificationResult, LabeledSegment


def test_perfect_match():
    gt = [(0.0, 10.0, "a")]
    pred = [(0.0, 10.0, "a")]
    assert compute_segment_accuracy(gt, pred) == 1.0


def test_wrong_label():
    gt = [(0.0, 10.0, "a")]
    pred = [(0.0, 10.0, "b")]
    assert compute_segment_accuracy(gt, pred) == 0.0


def test_no_prediction():
    gt = [(0.0, 10.0, "a")]
    assert compute_segment_accuracy(gt, []) == 0.0


def test_no_ground_truth_segments_gives_zero_not_division_error():
    assert compute_segment_accuracy([], []) == 0.0


def test_ignores_time_only_compares_label_by_position():
    """pred[i] é comparado a gt[i] só pelo rótulo — os tempos nem entram na
    conta, porque na prática pred[i] sempre compartilha a fronteira de
    gt[i] (a identificação roda sobre o próprio ground truth)."""
    gt = [(0.0, 10.0, "a")]
    pred = [(999.0, 1000.0, "a")]
    assert compute_segment_accuracy(gt, pred) == 1.0


def test_multiple_segments_mixed_correctness():
    gt = [(0.0, 10.0, "a"), (10.0, 20.0, "b"), (20.0, 30.0, "c")]
    pred = [(0.0, 10.0, "a"), (10.0, 20.0, "x"), (20.0, 30.0, "c")]
    assert compute_segment_accuracy(gt, pred) == pytest.approx(2 / 3, abs=1e-4)


def _fake_identify_item(item, method, limit=None, source_separation="none"):
    """Stub de injeção: devolve o próprio ground truth (accuracy perfeita)."""
    gt = item.ground_truth()
    return IdentificationResult(
        item_id=gt.item_id,
        video_file=gt.video_file,
        method=method,
        segments=[
            LabeledSegment(start_time=s.start_time, end_time=s.end_time, file=s.file)
            for s in gt.segments
        ],
    )


def test_run_identification_benchmark_aggregates_across_items(dataset_root, monkeypatch):
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    result = run_identification_benchmark(dataset_root, method="dejavu")

    assert result["method"] == "dejavu"
    assert result["items_evaluated"] == 2
    assert result["mean_segment_accuracy"] == 1.0
    assert set(result["items"]) == {"item-a", "item-b"}


def test_run_identification_benchmark_filters_by_item_id(dataset_root, monkeypatch):
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    result = run_identification_benchmark(dataset_root, method="dejavu", item_ids=["item-b"])
    assert result["items_evaluated"] == 1
    assert list(result["items"]) == ["item-b"]


def test_run_identification_benchmark_empty_dataset_raises(tmp_path):
    (tmp_path / "items").mkdir()
    with pytest.raises(ValueError):
        run_identification_benchmark(tmp_path, method="dejavu")


def test_run_identification_benchmark_passes_effective_limit_to_identify_item(dataset_root, monkeypatch):
    """Cada item do fixture tem GT terminando em 10.0s; limit=1800.0 (default)
    não deve ser repassado cru — o efetivo é min(limit, fim do GT)."""
    captured_limits = []

    def _spy_identify_item(item, method, limit=None, source_separation="none"):
        captured_limits.append(limit)
        return _fake_identify_item(item, method, limit=limit)

    monkeypatch.setattr(ident_bench, "identify_item", _spy_identify_item)
    run_identification_benchmark(dataset_root, method="dejavu")

    assert captured_limits == [10.0, 10.0]


# ── Cache incremental ──────────────────────────────────────────────────────

def _spy_identify_item(calls):
    def _run(item, method, limit=None, source_separation="none"):
        calls.append(item.item_id)
        return _fake_identify_item(item, method, limit=limit)
    return _run


def test_run_identification_benchmark_computes_all_items_without_cache(dataset_root, monkeypatch):
    calls = []
    monkeypatch.setattr(ident_bench, "identify_item", _spy_identify_item(calls))

    run_identification_benchmark(dataset_root, method="dejavu")

    assert sorted(calls) == ["item-a", "item-b"]


def test_run_identification_benchmark_reuses_cached_items(dataset_root, tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({
        "method": "dejavu",
        "items": {"item-a": {"segment_accuracy": 0.42, "effective_limit_sec": 10.0}},
    }))

    calls = []
    monkeypatch.setattr(ident_bench, "identify_item", _spy_identify_item(calls))

    result = run_identification_benchmark(dataset_root, method="dejavu", cache_path=cache_path)

    assert calls == ["item-b"]
    assert result["items"]["item-a"]["segment_accuracy"] == 0.42
    assert result["items"]["item-b"]["segment_accuracy"] == 1.0


def test_run_identification_benchmark_force_recomputes_everything(dataset_root, tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({
        "method": "dejavu",
        "items": {
            "item-a": {"segment_accuracy": 0.0, "effective_limit_sec": 10.0},
            "item-b": {"segment_accuracy": 0.0, "effective_limit_sec": 10.0},
        },
    }))

    calls = []
    monkeypatch.setattr(ident_bench, "identify_item", _spy_identify_item(calls))

    result = run_identification_benchmark(
        dataset_root, method="dejavu", cache_path=cache_path, force=True,
    )

    assert sorted(calls) == ["item-a", "item-b"]
    assert result["items"]["item-a"]["segment_accuracy"] == 1.0


def test_run_identification_benchmark_force_items_recomputes_only_those(dataset_root, tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({
        "method": "dejavu",
        "items": {
            "item-a": {"segment_accuracy": 0.0, "effective_limit_sec": 10.0},
            "item-b": {"segment_accuracy": 0.0, "effective_limit_sec": 10.0},
        },
    }))

    calls = []
    monkeypatch.setattr(ident_bench, "identify_item", _spy_identify_item(calls))

    run_identification_benchmark(
        dataset_root, method="dejavu", cache_path=cache_path, force_items=["item-b"],
    )

    assert calls == ["item-b"]


def test_run_identification_benchmark_drops_cached_items_no_longer_in_dataset(dataset_root, tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({
        "method": "dejavu",
        "items": {
            "item-a": {"segment_accuracy": 1.0, "effective_limit_sec": 10.0},
            "item-b": {"segment_accuracy": 1.0, "effective_limit_sec": 10.0},
            "item-c-removida": {"segment_accuracy": 1.0, "effective_limit_sec": 10.0},
        },
    }))

    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    result = run_identification_benchmark(dataset_root, method="dejavu", cache_path=cache_path)

    assert "item-c-removida" not in result["items"]
    assert result["items_evaluated"] == 2
