import numpy as np
import pytest

from mirbench.audio import SR
from mirbench.schemas import Segment, SegmentationResult
from mirbench.segmentation import SEGMENTERS
from mirbench.segmentation.fixed_grid import segment_fixed_grid


def _audio(seconds: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(round(seconds * sr)), dtype=np.float32)


def test_registered_under_fixed_grid():
    assert SEGMENTERS["fixed_grid"] is segment_fixed_grid


def test_exact_division_into_10s_windows():
    assert segment_fixed_grid(_audio(30.0), SR) == [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]


def test_keeps_final_partial_window():
    segs = segment_fixed_grid(_audio(25.0), SR)
    assert len(segs) == 3
    assert segs[-1] == pytest.approx((20.0, 25.0))


def test_custom_window_sec():
    segs = segment_fixed_grid(_audio(12.0), SR, window_sec=5.0)
    assert [(round(s, 3), round(e, 3)) for s, e in segs] == [(0.0, 5.0), (5.0, 10.0), (10.0, 12.0)]


def test_empty_audio_returns_no_segments():
    assert segment_fixed_grid(_audio(0.0), SR) == []


def test_no_zero_length_tail_on_exact_multiple():
    segs = segment_fixed_grid(_audio(20.0), SR)
    assert segs == [(0.0, 10.0), (10.0, 20.0)]
    assert all(e > s for s, e in segs)


def test_full_coverage_no_overlap_chronological():
    total = 47.3
    segs = segment_fixed_grid(_audio(total), SR)
    assert segs[0][0] == 0.0
    assert segs[-1][1] == pytest.approx(total, abs=0.05)
    for (s0, e0), (s1, e1) in zip(segs, segs[1:]):
        assert e0 == pytest.approx(s1)
        assert e0 > s0


def test_output_builds_valid_segmentation_result():
    segs = segment_fixed_grid(_audio(25.0), SR)
    SegmentationResult(
        item_id="x", video_file="x.mp4", method="fixed_grid",
        segments=[Segment(start_time=s, end_time=e) for s, e in segs],
    )
