import json

import pytest

import mirbench.benchmark.segmentation as seg_bench
from mirbench.benchmark.segmentation import boundary_scores, run_segmentation_benchmark
from mirbench.dataset import Item
from mirbench.schemas import Segment, SegmentationResult
from mirbench.segmentation import SEGMENTERS


def test_segment_item_truncates_audio_to_limit(tiny_video, monkeypatch):
    """O vídeo real do dataset varia de ~15min a mais de 4h, mas o ground
    truth nunca passa de ~30min — segment_item precisa truncar o áudio
    carregado, senão a separação harmônica processa o vídeo inteiro à toa
    (e, para os mais longos, estoura memória)."""
    captured = {}

    def _stub_segmenter(y, sr):
        captured["seconds"] = len(y) / sr
        return []

    monkeypatch.setitem(SEGMENTERS, "stub", _stub_segmenter)
    item = Item(item_id="test", root=tiny_video.parent)

    seg_bench.segment_item(item, "stub", limit=2.0)

    assert captured["seconds"] == pytest.approx(2.0, abs=0.1)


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


def test_boundary_scores_clips_segments_beyond_limit():
    """Um trecho que vai além do limite não deve contar sua fronteira final,
    já que o áudio carregado nem chega lá."""
    gt = [Segment(start_time=0.0, end_time=10.0), Segment(start_time=15.0, end_time=25.0)]
    pred = [Segment(start_time=0.0, end_time=10.0)]  # não viu o segundo trecho (fora do limite)
    scores = boundary_scores(gt, pred, windows=(0.5,), limit=12.0)
    # com limit=12, o segundo trecho do GT vira (12.0, 12.0) -> degenerado -> descartado
    assert scores["0.5s"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def _fake_perfect_segment_item(item, method, limit=None):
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


def test_run_segmentation_benchmark_reports_effective_limit(dataset_root, monkeypatch):
    """effective_limit_sec = min(limit, fim do GT) — cada item do fixture
    tem GT terminando em 10.0s."""
    monkeypatch.setattr(seg_bench, "segment_item", _fake_perfect_segment_item)

    result = run_segmentation_benchmark(dataset_root, method="self_similarity", limit=1800.0)

    for item_result in result["items"].values():
        assert item_result["effective_limit_sec"] == 10.0


def test_run_segmentation_benchmark_passes_effective_limit_to_segment_item(dataset_root, monkeypatch):
    captured_limits = []

    def _spy_segment_item(item, method, limit=None):
        captured_limits.append(limit)
        return _fake_perfect_segment_item(item, method, limit=limit)

    monkeypatch.setattr(seg_bench, "segment_item", _spy_segment_item)
    run_segmentation_benchmark(dataset_root, method="self_similarity", limit=5.0)

    # limit=5.0 é menor que o fim do GT (10.0) -> effective_limit = 5.0
    assert captured_limits == [5.0, 5.0]


# ── Cache incremental ──────────────────────────────────────────────────────

def _spy_segment_item(calls):
    def _run(item, method, limit=None):
        calls.append(item.item_id)
        return _fake_perfect_segment_item(item, method, limit=limit)
    return _run


def test_run_segmentation_benchmark_computes_all_items_without_cache(dataset_root, monkeypatch):
    calls = []
    monkeypatch.setattr(seg_bench, "segment_item", _spy_segment_item(calls))

    run_segmentation_benchmark(dataset_root, method="self_similarity")

    assert sorted(calls) == ["item-a", "item-b"]


def test_run_segmentation_benchmark_reuses_cached_items(dataset_root, tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({
        "method": "self_similarity",
        "items": {
            "item-a": {
                "windows": {"0.5s": {"precision": 0.11, "recall": 0.22, "f1": 0.33}},
                "gt_segments": 1, "pred_segments": 1, "effective_limit_sec": 10.0,
            },
        },
    }))

    calls = []
    monkeypatch.setattr(seg_bench, "segment_item", _spy_segment_item(calls))

    result = run_segmentation_benchmark(
        dataset_root, method="self_similarity", windows=(0.5,), cache_path=cache_path,
    )

    assert calls == ["item-b"]  # item-a veio do cache, não foi recalculado
    assert result["items"]["item-a"]["windows"]["0.5s"]["f1"] == 0.33
    assert result["items"]["item-b"]["windows"]["0.5s"]["f1"] == 1.0  # recalculado (perfeito)


def test_run_segmentation_benchmark_force_recomputes_everything(dataset_root, tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({
        "method": "self_similarity",
        "items": {
            "item-a": {"windows": {"0.5s": {"precision": 0.0, "recall": 0.0, "f1": 0.0}},
                       "gt_segments": 1, "pred_segments": 1, "effective_limit_sec": 10.0},
            "item-b": {"windows": {"0.5s": {"precision": 0.0, "recall": 0.0, "f1": 0.0}},
                       "gt_segments": 1, "pred_segments": 1, "effective_limit_sec": 10.0},
        },
    }))

    calls = []
    monkeypatch.setattr(seg_bench, "segment_item", _spy_segment_item(calls))

    result = run_segmentation_benchmark(
        dataset_root, method="self_similarity", windows=(0.5,), cache_path=cache_path, force=True,
    )

    assert sorted(calls) == ["item-a", "item-b"]
    assert result["items"]["item-a"]["windows"]["0.5s"]["f1"] == 1.0


def test_run_segmentation_benchmark_force_items_recomputes_only_those(dataset_root, tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({
        "method": "self_similarity",
        "items": {
            "item-a": {"windows": {"0.5s": {"precision": 0.0, "recall": 0.0, "f1": 0.0}},
                       "gt_segments": 1, "pred_segments": 1, "effective_limit_sec": 10.0},
            "item-b": {"windows": {"0.5s": {"precision": 0.0, "recall": 0.0, "f1": 0.0}},
                       "gt_segments": 1, "pred_segments": 1, "effective_limit_sec": 10.0},
        },
    }))

    calls = []
    monkeypatch.setattr(seg_bench, "segment_item", _spy_segment_item(calls))

    run_segmentation_benchmark(
        dataset_root, method="self_similarity", windows=(0.5,),
        cache_path=cache_path, force_items=["item-a"],
    )

    assert calls == ["item-a"]


def test_run_segmentation_benchmark_drops_cached_items_no_longer_in_dataset(dataset_root, tmp_path, monkeypatch):
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({
        "method": "self_similarity",
        "items": {
            "item-a": {"windows": {"0.5s": {"precision": 1.0, "recall": 1.0, "f1": 1.0}},
                       "gt_segments": 1, "pred_segments": 1, "effective_limit_sec": 10.0},
            "item-b": {"windows": {"0.5s": {"precision": 1.0, "recall": 1.0, "f1": 1.0}},
                       "gt_segments": 1, "pred_segments": 1, "effective_limit_sec": 10.0},
            "item-c-removida": {"windows": {"0.5s": {"precision": 1.0, "recall": 1.0, "f1": 1.0}},
                                 "gt_segments": 1, "pred_segments": 1, "effective_limit_sec": 10.0},
        },
    }))

    monkeypatch.setattr(seg_bench, "segment_item", _fake_perfect_segment_item)

    result = run_segmentation_benchmark(
        dataset_root, method="self_similarity", windows=(0.5,), cache_path=cache_path,
    )

    assert "item-c-removida" not in result["items"]
    assert result["items_evaluated"] == 2


def test_run_segmentation_benchmark_cache_miss_on_missing_window(dataset_root, tmp_path, monkeypatch):
    """Cache calculado com uma janela diferente da pedida agora -> recalcula."""
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({
        "method": "self_similarity",
        "items": {
            "item-a": {"windows": {"3.0s": {"precision": 1.0, "recall": 1.0, "f1": 1.0}},
                       "gt_segments": 1, "pred_segments": 1, "effective_limit_sec": 10.0},
        },
    }))

    calls = []
    monkeypatch.setattr(seg_bench, "segment_item", _spy_segment_item(calls))

    run_segmentation_benchmark(
        dataset_root, method="self_similarity", windows=(0.5,), cache_path=cache_path,
    )

    # item-a não tinha a janela 0.5s calculada -> precisou recalcular
    assert "item-a" in calls
