import numpy as np
import pytest

from experiments.segmentation_ablation.evaluate import (
    boundary_points,
    gt_boundary_types,
    item_scores,
    loio_select,
    oracle_ceiling,
    paired_bootstrap_ci,
    rank_order,
    selection_stability,
    type_hits,
)

GT = [(0.0, 10.0), (10.0, 25.0), (30.0, 40.0)]  # troca direta em 10 s; pausa entre 25 e 30 s


def test_item_scores_perfect_prediction():
    scores = item_scores(GT, GT, limit=40.0, windows=(0.5, 3.0))
    assert scores["0.5s"]["f1"] == pytest.approx(1.0)
    assert scores["3.0s"]["f1"] == pytest.approx(1.0)


def test_item_scores_shift_is_hit_only_inside_tolerance():
    pred = [(s + 2.0, e + 2.0) for s, e in GT]
    scores = item_scores(GT, pred, limit=42.0, windows=(0.5, 3.0))
    assert scores["0.5s"]["f1"] == pytest.approx(0.0)
    assert scores["3.0s"]["f1"] == pytest.approx(1.0)


def test_item_scores_extra_cut_lowers_precision_not_recall():
    pred = GT + [(40.0, 45.0)]
    scores = item_scores(GT, pred, limit=45.0, windows=(0.5,))
    assert scores["0.5s"]["recall"] == pytest.approx(1.0)
    assert scores["0.5s"]["precision"] < 1.0


def test_boundary_points_clip_and_merge_equal_times():
    pts = boundary_points([(0.0, 10.0), (10.0, 50.0)], limit=30.0)
    assert pts.tolist() == [0.0, 10.0, 30.0]


def test_gt_boundary_types_separates_direct_from_silence():
    types = dict(gt_boundary_types(GT, limit=40.0))
    assert types[10.0] == "direto"      # fim do 1º = início do 2º, sem folga
    assert types[25.0] == "silencio"    # fim antes de uma pausa de 5 s
    assert types[30.0] == "silencio"
    assert types[0.0] == "silencio"
    assert types[40.0] == "silencio"
    assert len(types) == 5


def test_type_hits_counts_per_kind():
    pred = [(0.4, 10.2), (10.2, 25.1)]       # acerta 0, 10 e 25; erra 30 e 40
    hits = type_hits(GT, pred, limit=40.0, tol=0.5)
    assert hits["direto"] == (1, 1)
    assert hits["silencio"] == (4, 2)


def test_oracle_ceiling_is_perfect_when_cuts_match_ground_truth():
    gt = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]
    assert oracle_ceiling(gt, [(0.0, 10.0), (10.0, 20.0)], limit=20.0) == pytest.approx(1.0)


def test_oracle_ceiling_loses_the_minority_part_of_a_mixed_segment():
    gt = [(0.0, 12.0, "a"), (12.0, 20.0, "b")]
    # um único trecho de 0 a 20 s recebe "a" (12 s contra 8 s): os 8 s de "b" são erro
    assert oracle_ceiling(gt, [(0.0, 20.0)], limit=20.0) == pytest.approx(12 / 20)


def test_loio_select_picks_best_on_remaining_items_and_reports_held_out_value():
    f1_3 = np.array([[0.5, 0.5, 0.5, 0.5],      # config 0: constante
                     [0.9, 0.9, 0.9, 0.0]])     # config 1: ótima, exceto no item 3
    f1_05 = np.zeros_like(f1_3)
    out = loio_select(f1_3, f1_05, complexity=np.array([0, 1]))
    assert out["chosen"].tolist() == [1, 1, 1, 1]
    assert out["f1_3"].tolist() == [0.9, 0.9, 0.9, 0.0]


def test_loio_select_tie_break_prefers_f1_05_then_simpler_config():
    f1_3 = np.array([[0.4, 0.4, 0.4], [0.4, 0.4, 0.4], [0.4, 0.4, 0.4]])
    f1_05 = np.array([[0.1, 0.1, 0.1], [0.3, 0.3, 0.3], [0.3, 0.3, 0.3]])
    out = loio_select(f1_3, f1_05, complexity=np.array([0, 5, 2]))
    assert out["chosen"].tolist() == [2, 2, 2]


def test_rank_order_f1_3_is_primary_then_f1_05_then_complexity():
    m3 = np.array([0.5, 0.5, 0.5, 0.6])
    m05 = np.array([0.1, 0.3, 0.3, 0.0])
    cx = np.array([0, 4, 1, 9])
    assert rank_order(m3, m05, cx).tolist() == [3, 2, 1, 0]       # 3 vence em F1@3 s; 2 e 1 empatam e 2 é mais simples
    assert rank_order(m3, m05, cx, criterion="f1_3").tolist() == [3, 2, 1, 0]


def test_rank_order_mean_uses_the_average_then_f1_3_then_complexity():
    m3 = np.array([0.6, 0.5, 0.5, 0.4])
    m05 = np.array([0.0, 0.3, 0.3, 0.8])
    cx = np.array([0, 4, 1, 0])
    assert rank_order(m3, m05, cx)[0] == 0                         # por F1@3 s vence a config 0 (média 0,30)
    assert rank_order(m3, m05, cx, criterion="mean").tolist() == [3, 2, 1, 0]   # média 0,60 / 0,40 / 0,40 / 0,30
    tie = rank_order(np.array([0.4, 0.6]), np.array([0.6, 0.4]), np.array([0, 5]), criterion="mean")
    assert tie.tolist() == [1, 0]                                  # médias iguais: maior F1@3 s antes da complexidade


def test_rank_order_rounds_means_to_9_decimals_before_comparing():
    m3 = np.array([0.5 + 1e-12, 0.5])
    m05 = np.array([0.2, 0.2])
    assert rank_order(m3, m05, np.array([3, 0])).tolist() == [1, 0]   # empate real: vence a menor complexidade


def test_rank_order_rejects_an_unknown_criterion():
    with pytest.raises(ValueError):
        rank_order(np.zeros(2), np.zeros(2), np.zeros(2), criterion="f1_05")


def test_loio_select_mean_criterion_picks_by_the_average_of_both_f1s_on_the_remaining_items():
    f1_3 = np.array([[0.6, 0.6, 0.6, 0.6],       # config 0: melhor só em F1@3 s
                     [0.4, 0.4, 0.4, 0.4]])      # config 1: melhor na média
    f1_05 = np.array([[0.0, 0.0, 0.0, 0.0],
                      [0.5, 0.5, 0.5, 0.1]])     # no item 3 a config 1 cai
    cx = np.array([0, 1])
    assert loio_select(f1_3, f1_05, cx)["chosen"].tolist() == [0, 0, 0, 0]
    out = loio_select(f1_3, f1_05, cx, criterion="mean")
    assert out["chosen"].tolist() == [1, 1, 1, 1]
    assert out["f1_3"].tolist() == [0.4] * 4
    assert out["f1_05"].tolist() == [0.5, 0.5, 0.5, 0.1]            # valores do item de fora


def test_selection_stability():
    assert selection_stability(np.array([3, 3, 3, 7])) == pytest.approx(0.75)


def test_paired_bootstrap_ci_excludes_zero_for_a_consistent_gain_and_not_for_noise():
    rng = np.random.default_rng(1)
    base = rng.random(20)
    mean, lo, hi = paired_bootstrap_ci(base + 0.1, base)
    assert mean == pytest.approx(0.1) and lo > 0
    noise = rng.normal(0, 0.1, 20)
    _, lo2, hi2 = paired_bootstrap_ci(base + noise, base)
    assert lo2 < 0 < hi2
