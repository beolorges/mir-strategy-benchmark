import numpy as np
import pytest

from experiments.segmentation_ablation import ceiling_table as ct
from mirbench.segmentation.fixed_grid import segment_fixed_grid
from mirbench.silence import SILENCE_FILE

# 0-10 faixa a, 10-20 faixa b, 20-30 silêncio (uma classe do GT)
GT = [(0.0, 10.0, "a"), (10.0, 20.0, "b"), (20.0, 30.0, SILENCE_FILE)]
LIMIT = 30.0


def _losses(r):
    return r["music_uncovered"] + r["silence_mixing"] + r["track_mixing"]


def test_grid_pairs_match_the_mirbench_fixed_grid():
    sr = 100
    for limit in (25.0, 30.0, 7.5):
        expected = segment_fixed_grid(np.zeros(int(limit * sr)), sr, 10.0)
        assert ct.grid_pairs(limit, 10.0) == pytest.approx(expected)


def test_a_segment_over_silence_is_a_hit_for_the_oracle():
    r = ct.oracle_ceiling(GT, [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)], LIMIT)
    assert r["a_star"] == pytest.approx(1.0) and _losses(r) == pytest.approx(0.0)


def test_a_mixed_segment_costs_its_minority_and_the_loss_is_split_by_kind():
    # 1º trecho: 10 s de a e 5 s de b -> perde 5 s de b (mistura de faixas)
    # 2º trecho: 5 s de b e 10 s de silêncio -> o oráculo diz silêncio e perde 5 s de b (mistura silêncio-música)
    r = ct.oracle_ceiling(GT, [(0.0, 15.0), (15.0, 30.0)], LIMIT)
    assert r["a_star"] == pytest.approx(20 / 30)
    assert r["track_mixing"] == pytest.approx(5 / 30)
    assert r["silence_mixing"] == pytest.approx(5 / 30)
    assert r["music_uncovered"] == pytest.approx(0.0)


def test_uncovered_music_is_a_loss_but_uncovered_silence_is_not():
    r = ct.oracle_ceiling(GT, [(0.0, 10.0)], LIMIT)     # b (10 s) sem cobertura; o silêncio sem cobertura acerta
    assert r["a_star"] == pytest.approx(20 / 30)
    assert r["music_uncovered"] == pytest.approx(10 / 30)


def test_silence_inside_a_music_segment_is_silence_mixing():
    r = ct.oracle_ceiling(GT, [(10.0, 30.0)], LIMIT)    # b (10 s) e silêncio (10 s): empate -> o 1º rótulo do GT, b
    assert r["silence_mixing"] == pytest.approx(10 / 30)   # os 10 s de silêncio levam o rótulo b
    assert r["music_uncovered"] == pytest.approx(10 / 30)  # e os 10 s de a ficam sem trecho
    assert r["track_mixing"] == pytest.approx(0.0) and r["a_star"] == pytest.approx(10 / 30)


def test_losses_always_add_up_to_one_minus_the_ceiling():
    for pairs in ([(0.0, 7.0), (7.0, 19.0), (19.0, 24.0)], [(2.0, 28.0)], [(0.0, 5.0), (5.0, 10.0)], ct.grid_pairs(LIMIT, 4.0)):
        r = ct.oracle_ceiling(GT, pairs, LIMIT)
        assert r["a_star"] + _losses(r) == pytest.approx(1.0)
        assert r["n_segments"] == len(pairs)


def test_ground_truth_pairs_reach_one():
    r = ct.oracle_ceiling(GT, [(s, e) for s, e, _ in GT], LIMIT)
    assert r["a_star"] == pytest.approx(1.0)


def test_gt_frame_accuracy_uses_run_predictions():
    runs = [{"start_time": 0.0, "end_time": 10.0, "pred": "a"}, {"start_time": 10.0, "end_time": 20.0, "pred": "x"}]
    # o silêncio final não tem trecho previsto: o quadro sem trecho é silêncio e o GT também
    assert ct.gt_frame_accuracy(GT, runs, LIMIT) == pytest.approx(10 / 30 + 10 / 30, abs=1e-3)


def test_build_table_reports_the_ceiling_the_losses_and_the_ratio():
    r = ct.oracle_ceiling(GT, [(0.0, 15.0), (15.0, 30.0)], LIMIT)
    per_item = {"fixed_grid": {"i1": r, "i2": r}}
    text = ct.build_table(per_item, {("fixed_grid", "nmfp"): 0.5}, {"nmfp": 0.4})
    assert "A*" in text and "música não coberta" in text and "mistura silêncio-música" in text
    assert "| `fixed_grid` | `nmfp` | 0.500 | 0.667 | 0.750 |" in text
    assert "| `nmfp` | 0.400 |" in text
    text.encode("utf-8")
