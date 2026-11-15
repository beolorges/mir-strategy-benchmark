import numpy as np
import pytest

from experiments.segmentation_ablation import ceiling_table as ct
from mirbench.segmentation.fixed_grid import segment_fixed_grid

# 0-10 faixa a, 10-20 faixa b, 20-30 sem música
GT = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]
LIMIT = 30.0


def test_grid_pairs_match_the_mirbench_fixed_grid():
    sr = 100
    for limit in (25.0, 30.0, 7.5):
        expected = segment_fixed_grid(np.zeros(int(limit * sr)), sr, 10.0)
        assert ct.grid_pairs(limit, 10.0) == pytest.approx(expected)


def test_ceilings_differ_only_when_a_segment_has_no_music():
    pairs = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
    a_empty, a_track = ct.oracle_ceilings(GT, pairs, LIMIT)
    assert a_empty == pytest.approx(1.0)          # o oráculo responde "sem música" no último trecho
    assert a_track == pytest.approx(20 / 30, abs=1e-3)  # só nomeando faixas, o silêncio vira erro (frame_accuracy arredonda a 4 casas)


def test_ceiling_of_a_mixed_segment_is_its_majority_share():
    pairs = [(0.0, 15.0), (15.0, 30.0)]            # o 1º tem 10 s de a e 5 s de b; o 2º tem 5 s de b e 10 s de silêncio
    a_empty, a_track = ct.oracle_ceilings(GT, pairs, LIMIT)
    assert a_empty == pytest.approx(15 / 30)
    assert a_track == pytest.approx(15 / 30)


def test_ground_truth_pairs_reach_one_in_both_ceilings():
    # os 10 s finais ficam sem cobertura: "sem música" no GT e na previsão, logo acerto
    a_empty, a_track = ct.oracle_ceilings(GT, [(s, e) for s, e, _ in GT], LIMIT)
    assert a_empty == pytest.approx(1.0)
    assert a_track == pytest.approx(1.0)


def test_uncovered_silence_is_a_hit():
    # sem cobertura nos 10 s finais: o quadro sem trecho é "sem música" e o GT também
    _, a_track = ct.oracle_ceilings(GT, [(0.0, 10.0), (10.0, 20.0)], LIMIT)
    assert a_track == pytest.approx(1.0)


def test_composition_purity_and_multi_track_time():
    comp = ct.composition(GT, [(0.0, 15.0), (15.0, 30.0)], LIMIT)
    assert comp["n_segments"] == 2
    assert comp["covered"] == pytest.approx(30.0)
    assert comp["music_time"] == pytest.approx(20.0)
    assert comp["music_covered"] == pytest.approx(20.0)
    assert comp["silence_covered"] == pytest.approx(10.0)
    assert comp["majority_time"] == pytest.approx(10.0 + 5.0)   # a=10 no 1º, b=5 no 2º
    assert comp["multi_track_time"] == pytest.approx(15.0)      # só o 1º tem 2 faixas com >= 1 s
    assert comp["n_multi_track"] == 1
    assert comp["n_short"] == 0


def test_composition_ignores_tiny_overlaps_for_track_count():
    comp = ct.composition(GT, [(0.0, 10.4)], LIMIT)             # 0,4 s de b: abaixo de 1 s
    assert comp["n_multi_track"] == 0


def test_gt_frame_accuracy_uses_run_predictions():
    runs = [{"start_time": 0.0, "end_time": 10.0, "pred": "a"}, {"start_time": 10.0, "end_time": 20.0, "pred": "x"}]
    assert ct.gt_frame_accuracy(GT, runs, LIMIT) == pytest.approx(10 / 30 + 10 / 30, abs=1e-3)


def test_build_table_reports_both_ceilings_and_the_ratio():
    pairs = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
    a_e, a_c = ct.oracle_ceilings(GT, pairs, LIMIT)
    per_item = {"fixed_grid": {"i1": {"a_empty": a_e, "a_track": a_c, "comp": ct.composition(GT, pairs, LIMIT)},
                               "i2": {"a_empty": a_e, "a_track": a_c, "comp": ct.composition(GT, pairs, LIMIT)}}}
    text = ct.build_table(per_item, {("fixed_grid", "nmfp"): 0.5}, {"nmfp": 0.4})
    assert "A*_∅" in text and "A*_C" in text
    assert "| `fixed_grid` | `nmfp` | 0.500 | 0.667 | 0.750 |" in text
    assert "| `nmfp` | 0.400 |" in text
    text.encode("utf-8")
