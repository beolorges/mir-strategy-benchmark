import numpy as np
import pytest

from experiments.segmentation_ablation import confidence_normalization as cn
from mirbench.benchmark.pipeline import selective_stats

GT = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]  # 20-30 s sem música
LIMIT = 30.0
SEGS = [
    {"start_time": 0.0, "end_time": 10.0, "pred": "a", "confidence": 0.9},
    {"start_time": 10.0, "end_time": 20.0, "pred": "x", "confidence": 0.3},
    {"start_time": 20.0, "end_time": 30.0, "pred": "a", "confidence": 0.1},
]
DUR = np.array([10.0, 10.0, 10.0])


def test_minmax_maps_item_range_to_unit_interval():
    out = cn.normalize(np.array([0.2, 0.5, 0.8]), DUR, "minmax")
    assert out.tolist() == pytest.approx([0.0, 0.5, 1.0])


def test_minmax_constant_item_is_kept_entirely():
    assert cn.normalize(np.array([0.4, 0.4]), np.array([1.0, 1.0]), "minmax").tolist() == [1.0, 1.0]


def test_robust_clips_outliers_before_scaling():
    conf = np.concatenate([[0.0], np.linspace(0.4, 0.6, 98), [1.0]])
    out = cn.normalize(conf, np.ones(100), "robust")
    assert out.min() == 0.0 and out.max() == 1.0
    assert (out == 0.0).sum() > 1 and (out == 1.0).sum() > 1  # as pontas foram aparadas


def test_rank_is_the_share_of_time_with_lower_confidence():
    out = cn.normalize(np.array([0.1, 0.5, 0.9, 0.9]), np.array([10.0, 10.0, 5.0, 5.0]), "rank")
    assert out.tolist() == pytest.approx([0.0, 10 / 30, 20 / 30, 20 / 30])


def test_raw_is_unchanged_and_unknown_mode_raises():
    c = np.array([0.1, 0.2])
    assert cn.normalize(c, DUR[:2], "raw").tolist() == c.tolist()
    with pytest.raises(ValueError):
        cn.normalize(c, DUR[:2], "zscore")


@pytest.mark.parametrize("threshold", [0.0, 0.2, 0.5, 0.95])
def test_window_table_matches_selective_stats(threshold):
    table = cn.window_table(GT, SEGS, LIMIT)
    keep = np.array([s["confidence"] >= threshold for s in SEGS])
    got = cn.stats_for_keep(table, keep)
    triples = [(s["start_time"], s["end_time"], s["pred"], s["confidence"]) for s in SEGS]
    ref = selective_stats(GT, triples, 1.0, LIMIT, threshold)
    assert got["retained_frames"] == ref["retained_frames"]
    assert got["retained_hits"] == ref["retained_hits"]
    assert got["frame_accuracy"] == pytest.approx(ref["frame_accuracy"])
    assert got["loss_rate"] == pytest.approx(ref["loss_rate"])
    if ref["music_coverage"] is not None:
        assert got["music_coverage"] == pytest.approx(ref["music_coverage"])


def _toy():
    """Dois itens com escalas diferentes: no B todas as confianças são baixas, mas a ordem é a certa."""
    gt = {"A": GT, "B": GT}
    segs_b = [dict(s, confidence=c) for s, c in zip(SEGS, (0.25, 0.12, 0.10))]
    return gt, {"A": {"effective_limit_sec": LIMIT, "segments": SEGS}, "B": {"effective_limit_sec": LIMIT, "segments": segs_b}}


def test_normalization_rescues_the_low_scale_item():
    gt, detail = _toy()
    curves = cn.build_curves(gt, detail, thresholds=(0.0, 0.3))
    raw_loss_b = curves["raw"]["per_item_loss"][1][1]
    minmax_loss_b = curves["minmax"]["per_item_loss"][1][1]
    assert raw_loss_b == pytest.approx(1.0)       # com limiar 0,3 cru, o item B perde tudo
    assert minmax_loss_b < 1.0                    # normalizado, o melhor trecho do B sobrevive


def test_accuracy_at_loss_interpolates_along_the_curve():
    thresholds = np.array([0.0, 0.5, 1.0])
    retained = np.array([100.0, 60.0, 20.0])
    hits = np.array([50.0, 36.0, 16.0])
    acc = cn.accuracy_at_loss(retained, hits, 100.0, thresholds, 0.2)
    assert acc == pytest.approx(0.5 + (0.6 - 0.5) * (0.2 / 0.4))   # perda 0,2 fica entre os dois primeiros pontos


def test_report_is_built_and_encodable():
    gt, detail = _toy()
    gt = {f"i{k}": GT for k in range(4)}
    detail = {f"i{k}": {"effective_limit_sec": LIMIT, "segments": SEGS} for k in range(4)}
    res = cn.run_ablation(gt, detail, n_boot=50, seed=0)
    text = cn.build_report("toy", res)
    assert "min-max" in text and "mesma perda" in text
    assert "Acerto por item" in text and "| i0 |" in text
    assert res["items_at_headline"]["minmax"]["per_item_accuracy_unfiltered"]["i0"] == pytest.approx(10 / 30)
    text.encode("utf-8")


def test_loss_at_accuracy_interpolates_the_first_crossing():
    thresholds = np.array([0.0, 0.5, 1.0])
    retained = np.array([100.0, 60.0, 20.0])
    hits = np.array([50.0, 36.0, 16.0])  # acerto 0,5 -> 0,6 -> 0,8 ; perda 0 -> 0,4 -> 0,8
    assert cn.loss_at_accuracy(retained, hits, 100.0, thresholds, 0.7) == pytest.approx(0.4 + 0.4 * (0.1 / 0.2))
    assert cn.loss_at_accuracy(retained, hits, 100.0, thresholds, 0.5) == pytest.approx(0.0)
    assert cn.loss_at_accuracy(retained, hits, 100.0, thresholds, 0.95) is None


def test_ablation_reports_the_loss_needed_for_a_target_accuracy_and_the_hours_left():
    gt = {f"i{k}": GT for k in range(4)}
    detail = {f"i{k}": {"effective_limit_sec": LIMIT, "segments": SEGS} for k in range(4)}
    res = cn.run_ablation(gt, detail, n_boot=20, seed=0)
    need = res["loss_for_accuracy"]
    assert set(need) == set(cn.MODES)
    assert need["raw"][0.95] is None or 0.0 <= need["raw"][0.95] <= 1.0
    assert res["total_hours"] == pytest.approx(4 * 30 / 3600)
    text = cn.build_report("toy", res)
    assert "acerto-alvo" in text


def test_value_at_accuracy_interpolates_any_curve_and_none_when_never_reached():
    thresholds = np.array([0.0, 0.5, 1.0])
    retained = np.array([100.0, 60.0, 20.0])
    hits = np.array([50.0, 36.0, 16.0])
    music_kept = np.array([1.0, 0.8, 0.2])
    assert cn.value_at_accuracy(music_kept, retained, hits, thresholds, 0.7) == pytest.approx(0.8 + (0.2 - 0.8) * 0.5)
    assert cn.value_at_accuracy(music_kept, retained, hits, thresholds, 0.5) == pytest.approx(1.0)
    assert cn.value_at_accuracy(music_kept, retained, hits, thresholds, 0.95) is None


def test_ablation_reports_the_music_kept_at_each_target():
    gt = {f"i{k}": GT for k in range(4)}
    detail = {f"i{k}": {"effective_limit_sec": LIMIT, "segments": SEGS} for k in range(4)}
    res = cn.run_ablation(gt, detail, n_boot=20, seed=0)
    kept = res["music_kept_for_accuracy"]
    assert set(kept) == set(cn.MODES) and set(kept["raw"]) == set(cn.TARGET_ACCURACIES)
    for mode in cn.MODES:
        for v in kept[mode].values():
            assert v is None or 0.0 <= v <= 1.0
    assert "música anotada" in cn.build_report("toy", res)


def test_result_dumps_to_json_and_back(tmp_path):
    gt = {f"i{k}": GT for k in range(3)}
    detail = {f"i{k}": {"effective_limit_sec": LIMIT, "segments": SEGS} for k in range(3)}
    res = cn.run_ablation(gt, detail, n_boot=10, seed=0)
    path = tmp_path / "res.json"
    cn.dump_json(res, path)
    back = __import__("json").loads(path.read_text(encoding="utf-8"))
    assert back["n_items"] == 3 and set(back["headline"]) == set(cn.MODES)
    assert "0.2" in back["matched"] and back["loss_for_accuracy"]["raw"]["0.9"] is None or isinstance(back["loss_for_accuracy"]["raw"]["0.9"], float)
