import numpy as np
import pytest

from mirbench.audio import SR, load_waveform
from mirbench.segmentation import SEGMENTERS
from mirbench.segmentation.self_similarity import segment_self_similarity

from .conftest import chord, silence


def test_registered_under_self_similarity():
    assert SEGMENTERS["self_similarity"] is segment_self_similarity


def test_finds_boundary_between_two_distant_chords(two_tone_wav):
    y = load_waveform(two_tone_wav)
    segments = segment_self_similarity(y, SR)

    assert len(segments) == 2

    first, second = segments
    # 10s de C maior, 2s de silêncio, 10s de F# maior — a fronteira cai perto de t=10-12s
    assert first[0] == pytest.approx(0.0, abs=1.0)
    assert first[1] == pytest.approx(10.0, abs=1.5)
    assert second[0] == pytest.approx(12.0, abs=1.5)
    assert second[1] == pytest.approx(22.0, abs=1.5)


def test_returns_no_segments_for_pure_silence():
    y = silence(5.0)
    assert segment_self_similarity(y, SR) == []


def test_returns_one_segment_for_continuous_music():
    y = chord([261.63, 329.63, 392.00], 8.0)
    segments = segment_self_similarity(y, SR)
    assert len(segments) == 1
    start, end = segments[0]
    assert start == pytest.approx(0.0, abs=1.0)
    assert end == pytest.approx(8.0, abs=1.0)


def test_ignores_music_shorter_than_min_duration():
    """Blips menores que MIN_MUSIC_SEC não geram segmento."""
    y = np.concatenate([silence(1.0), chord([440.0], 2.0), silence(1.0)])
    segments = segment_self_similarity(y, SR)
    assert segments == []


def test_segments_are_chronological_and_non_overlapping():
    y = np.concatenate([
        chord([261.63, 329.63, 392.00], 10.0),
        silence(2.0),
        chord([369.99, 466.16, 554.37], 10.0),
    ])
    segments = segment_self_similarity(y, SR)
    for (s0, e0), (s1, e1) in zip(segments, segments[1:]):
        assert e0 <= s1
    for s, e in segments:
        assert s < e
