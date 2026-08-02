import numpy as np
import pytest

from mirbench.audio import SR, load_waveform
from mirbench.segmentation import SEGMENTERS
from mirbench.segmentation.energy import segment_energy
from mirbench.segmentation.self_similarity import segment_self_similarity

from .conftest import chord, silence


def test_registered_under_energy():
    assert SEGMENTERS["energy"] is segment_energy


def test_finds_boundary_between_two_distant_chords(two_tone_wav):
    """Mesmo gate de energia/silêncio da Fase 1 do Método A — a fronteira
    entre os dois blocos separados por silêncio é achada igual."""
    y = load_waveform(two_tone_wav)
    segments = segment_energy(y, SR)

    assert len(segments) == 2
    first, second = segments
    assert first[0] == pytest.approx(0.0, abs=1.0)
    assert first[1] == pytest.approx(10.0, abs=1.5)
    assert second[0] == pytest.approx(12.0, abs=1.5)
    assert second[1] == pytest.approx(22.0, abs=1.5)


def test_returns_no_segments_for_pure_silence():
    assert segment_energy(silence(5.0), SR) == []


def test_returns_one_segment_for_continuous_music():
    y = chord([261.63, 329.63, 392.00], 8.0)
    segments = segment_energy(y, SR)
    assert len(segments) == 1
    start, end = segments[0]
    assert start == pytest.approx(0.0, abs=1.0)
    assert end == pytest.approx(8.0, abs=1.0)


def test_ignores_music_shorter_than_min_duration():
    y = np.concatenate([silence(1.0), chord([440.0], 2.0), silence(1.0)])
    assert segment_energy(y, SR) == []


def test_never_produces_more_segments_than_self_similarity():
    """Ablação: energy é só a Fase 1 de self_similarity (sem a Fase 2 de
    novidade), então nunca corta MAIS do que self_similarity — só igual ou
    menos, já que ela só reduz regiões, nunca as subdivide."""
    y = np.concatenate([
        chord([261.63, 329.63, 392.00], 10.0),
        silence(2.0),
        chord([369.99, 466.16, 554.37], 10.0),
    ])
    energy_segments = segment_energy(y, SR)
    self_similarity_segments = segment_self_similarity(y, SR)
    assert len(energy_segments) <= len(self_similarity_segments)
