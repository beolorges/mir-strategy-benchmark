import pytest

from experiments.segmentation_ablation import dataset_stats as ds


def test_covered_seconds_merges_overlaps_and_clips_to_the_limit():
    assert ds.covered_seconds([(0, 10), (5, 20), (30, 40)], 100) == pytest.approx(30)
    assert ds.covered_seconds([(0, 10), (90, 120)], 100) == pytest.approx(20)
    assert ds.covered_seconds([], 100) == 0.0


def test_item_stats_counts_unannotated_time_up_to_the_last_segment():
    st = ds.item_stats([(0, 10, "a"), (20, 40, "b"), (40, 50, "a")])
    assert st["n_segments"] == 3 and st["n_tracks"] == 2 and st["limit_sec"] == 50
    assert st["music_sec"] == pytest.approx(40) and st["unannotated_share"] == pytest.approx(0.2)


def test_item_stats_limit_is_capped_at_1800_s():
    st = ds.item_stats([(0, 1000, "a"), (1500, 2500, "b")])
    assert st["limit_sec"] == 1800 and st["music_sec"] == pytest.approx(1300)


def test_summarize_pools_items():
    items = {"x": ds.item_stats([(0, 10, "a"), (20, 40, "b")]), "y": ds.item_stats([(0, 100, "a")])}
    s = ds.summarize(items)
    assert s["n_items"] == 2 and s["n_segments"] == 3
    assert (s["segment_sec_min"], s["segment_sec_median"], s["segment_sec_max"]) == (10, 20, 100)
    assert s["unannotated_share_mean"] == pytest.approx((10 / 40 + 0) / 2)
    assert s["unannotated_share_pooled"] == pytest.approx(10 / 140)
