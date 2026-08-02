import pytest

import mirbench.benchmark.identification as ident_bench
from mirbench.benchmark.identification import compute_accuracies, run_identification_benchmark
from mirbench.schemas import IdentificationResult, LabeledSegment


def test_perfect_match():
    gt = [(0.0, 10.0, "a")]
    pred = [(0.0, 10.0, "a")]
    music_acc, full_acc = compute_accuracies(gt, pred, limit=10.0)
    assert music_acc == 1.0
    assert full_acc == 1.0


def test_wrong_label_scores_zero_on_both_metrics():
    gt = [(0.0, 10.0, "a")]
    pred = [(0.0, 10.0, "b")]
    music_acc, full_acc = compute_accuracies(gt, pred, limit=10.0)
    assert music_acc == 0.0
    assert full_acc == 0.0


def test_no_prediction():
    gt = [(0.0, 10.0, "a")]
    music_acc, full_acc = compute_accuracies(gt, [], limit=10.0)
    assert music_acc == 0.0
    assert full_acc == 0.0


def test_silence_correctly_predicted_as_silence():
    """Sem música no GT, sem previsão — full_accuracy recompensa o silêncio certo."""
    music_acc, full_acc = compute_accuracies([], [], limit=10.0)
    assert music_acc == 0.0
    assert full_acc == 1.0


def test_false_positive_on_silence():
    """GT é silêncio, mas o modelo previu algo — full_accuracy penaliza."""
    pred = [(0.0, 10.0, "a")]
    music_acc, full_acc = compute_accuracies([], pred, limit=10.0)
    assert music_acc == 0.0
    assert full_acc == 0.0


def test_partial_overlap_correct_label():
    gt = [(0.0, 10.0, "a")]
    pred = [(5.0, 15.0, "a")]
    music_acc, full_acc = compute_accuracies(gt, pred, limit=15.0)
    assert music_acc == pytest.approx(0.5)
    assert full_acc == pytest.approx(5.0 / 15.0, abs=1e-4)


def test_segments_beyond_limit_are_clipped():
    gt = [(0.0, 20.0, "a")]
    pred = [(0.0, 20.0, "a")]
    music_acc, full_acc = compute_accuracies(gt, pred, limit=10.0)
    assert music_acc == 1.0
    assert full_acc == 1.0


def test_multiple_segments_mixed_correctness():
    gt = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]
    pred = [(0.0, 10.0, "a"), (10.0, 20.0, "c")]
    music_acc, full_acc = compute_accuracies(gt, pred, limit=20.0)
    assert music_acc == pytest.approx(0.5)


def _fake_identify_item(item, method, limit=None):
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
    assert result["mean_music_accuracy"] == 1.0
    assert result["mean_full_accuracy"] == 1.0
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

    def _spy_identify_item(item, method, limit=None):
        captured_limits.append(limit)
        return _fake_identify_item(item, method, limit=limit)

    monkeypatch.setattr(ident_bench, "identify_item", _spy_identify_item)
    run_identification_benchmark(dataset_root, method="dejavu")

    assert captured_limits == [10.0, 10.0]
