import numpy as np
import pytest

from mirbench.audio import SR
from mirbench.segmentation import SEGMENTERS
from mirbench.segmentation.energy import segment_energy
from mirbench.segmentation.gated_grid import segment_gated_grid, split_region

from .conftest import chord, silence

CHORD = [261.63, 329.63, 392.00]


def test_registered_under_gated_grid():
    assert SEGMENTERS["gated_grid"] is segment_gated_grid


def test_split_region_exact_multiple():
    assert split_region(5.0, 35.0) == [(5.0, 15.0), (15.0, 25.0), (25.0, 35.0)]


def test_split_region_keeps_a_remainder_of_at_least_half_a_window():
    assert split_region(0.0, 25.0) == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)]


def test_split_region_merges_a_short_remainder_into_the_last_window():
    assert split_region(0.0, 23.0) == [(0.0, 10.0), (10.0, 23.0)]


def test_split_region_shorter_than_a_window_is_one_window():
    assert split_region(3.0, 9.0) == [(3.0, 9.0)]


def test_split_region_custom_window():
    assert split_region(0.0, 12.0, window_sec=5.0) == [(0.0, 5.0), (5.0, 12.0)]


def test_split_region_windows_are_contiguous_and_cover_the_region():
    for length in (6.0, 10.0, 14.9, 15.0, 27.3, 61.0):
        windows = split_region(2.0, 2.0 + length)
        assert windows[0][0] == pytest.approx(2.0)
        assert windows[-1][1] == pytest.approx(2.0 + length)
        assert all(a[1] == pytest.approx(b[0]) for a, b in zip(windows, windows[1:]))
        assert all(e - s >= 5.0 - 1e-6 for s, e in windows if length >= 10.0)


def test_no_window_inside_the_silence_gap():
    y = np.concatenate([chord(CHORD, 24.0), silence(8.0), chord([369.99, 466.16, 554.37], 12.0)])
    segments = segment_gated_grid(y, SR)
    assert segments, "esperava janelas nas duas regiões de música"
    # a lacuna fica sem cobertura: nenhuma janela cobre o miolo de 24 a 32 s
    assert not any(s < 31.0 and e > 25.0 for s, e in segments)
    assert segments[0][0] == pytest.approx(0.0, abs=1.0)
    assert segments[-1][1] == pytest.approx(44.0, abs=1.5)


def test_windows_cover_exactly_the_energy_regions():
    y = np.concatenate([chord(CHORD, 24.0), silence(8.0), chord([369.99, 466.16, 554.37], 12.0)])
    regions = segment_energy(y, SR)
    segments = segment_gated_grid(y, SR)
    for start, end in regions:
        inside = [(s, e) for s, e in segments if s >= start - 1e-6 and e <= end + 1e-6]
        assert inside[0][0] == pytest.approx(start)
        assert inside[-1][1] == pytest.approx(end)
        assert sum(e - s for s, e in inside) == pytest.approx(end - start)


def test_returns_no_segments_for_pure_silence():
    assert segment_gated_grid(silence(20.0), SR) == []


def test_segments_are_disjoint_and_sorted():
    y = np.concatenate([chord(CHORD, 17.0), silence(4.0), chord(CHORD, 33.0)])
    segments = segment_gated_grid(y, SR)
    assert all(e > s for s, e in segments)
    assert all(a[1] <= b[0] + 1e-6 for a, b in zip(segments, segments[1:]))
