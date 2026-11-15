import numpy as np
import pytest

from experiments.segmentation_ablation import confidence_discard as cd

GT = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]  # 20-30 s sem música
LIMIT = 30.0


SEGMENTS = [
    {"start_time": 0.0, "end_time": 10.0, "pred": "a", "confidence": 0.9, "gt_labels": 1, "correct": True},
    {"start_time": 10.0, "end_time": 20.0, "pred": "x", "confidence": 0.3, "gt_labels": 1, "correct": False},
    {"start_time": 20.0, "end_time": 30.0, "pred": "a", "confidence": 0.1, "gt_labels": 0, "correct": False},
]


def test_no_discard_counts():
    c = cd.evaluate_keep(GT, SEGMENTS, np.array([True, True, True]), LIMIT)
    assert c["hits"] == 10 and c["retained"] == 30 and c["music"] == 20 and c["silence"] == 10
    assert c["silence_discarded"] == 0


def test_discarding_the_silent_window_turns_it_into_a_hit():
    c = cd.evaluate_keep(GT, SEGMENTS, np.array([True, True, False]), LIMIT)
    assert c["hits"] == 20                      # 10 de "a" + 10 quadros de silêncio agora corretos
    assert c["retained"] == 20 and c["retained_hits"] == 10
    assert c["silence_discarded"] == 10 and c["music_retained"] == 20


def test_discarding_a_music_window_loses_coverage_and_the_hit():
    c = cd.evaluate_keep(GT, SEGMENTS, np.array([False, True, True]), LIMIT)
    assert c["hits"] == 0 and c["music_retained"] == 10


def test_summarize_precision_and_coverage():
    rows = [cd.evaluate_keep(GT, SEGMENTS, np.array([True, True, False]), LIMIT)]
    s = cd.summarize(rows)
    assert s["frame_accuracy"] == pytest.approx(20 / 30)
    assert s["precision"] == pytest.approx(10 / 20)
    assert s["music_coverage"] == pytest.approx(1.0)
    assert s["silence_discarded"] == pytest.approx(1.0)


def test_none_confidence_is_discarded_first():
    segs = [dict(SEGMENTS[0], confidence=None), SEGMENTS[1]]
    assert cd.confidences(segs).tolist() == [-1.0, 0.3]


def test_threshold_for_fraction_discards_the_lowest_by_time():
    t = cd.threshold_for_fraction(SEGMENTS, 0.34)         # 10 s de 30 s: só a janela de confiança 0,1
    kept = cd.confidences(SEGMENTS) >= t
    assert kept.tolist() == [True, True, False]
    assert cd.threshold_for_fraction(SEGMENTS, 0.0) == -np.inf


def test_auc_perfect_and_inverted():
    score = np.array([0.1, 0.2, 0.8, 0.9])
    pos = np.array([False, False, True, True])
    assert cd.auc(score, pos) == pytest.approx(1.0)
    assert cd.auc(-score, pos) == pytest.approx(0.0)


def test_run_simulation_and_report_on_a_toy_dataset():
    gt = {f"i{k}": GT for k in range(4)}
    detail = {f"i{k}": {"effective_limit_sec": LIMIT, "segments": SEGMENTS} for k in range(4)}
    res = cd.run_simulation(gt, detail)
    assert res["no_discard"]["frame_accuracy"] == pytest.approx(10 / 30)
    assert res["perfect_detector"]["frame_accuracy"] == pytest.approx(20 / 30)
    assert res["auc_music_detector"] == pytest.approx(1.0)       # a janela sem música tem a menor confiança
    text = cd.build_report("toy", res)
    assert "Limiar global" in text and "Validação deixando um item de fora" in text
    text.encode("utf-8")
