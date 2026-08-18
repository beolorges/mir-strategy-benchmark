"""Testes da métrica frame-level (pipeline.py). Sem modelos — Python puro."""

import pytest

from mirbench.benchmark.pipeline import NO_MUSIC, frame_accuracy, frame_labels


def _labeled(segments):
    """Converte [(start, end, label), ...] para lista de tuplas (3-element)."""
    return segments


# ---------------------------------------------------------------------------
# frame_labels
# ---------------------------------------------------------------------------

def test_frame_labels_perfect_coverage():
    """Um segmento cobrindo exatamente [0, 3) → 3 frames com o rótulo correto."""
    segs = [(0.0, 3.0, "track_a")]
    labels = frame_labels(segs, resolution=1.0, limit=3.0)
    assert labels == ["track_a", "track_a", "track_a"]


def test_frame_labels_gap_becomes_no_music():
    """Dois segmentos com gap de 1s → frame central = NO_MUSIC."""
    segs = [(0.0, 1.0, "track_a"), (2.0, 3.0, "track_b")]
    labels = frame_labels(segs, resolution=1.0, limit=3.0)
    assert labels == ["track_a", NO_MUSIC, "track_b"]


def test_frame_labels_empty_segments():
    """Sem segmentos → todos os frames são NO_MUSIC."""
    labels = frame_labels([], resolution=1.0, limit=3.0)
    assert labels == [NO_MUSIC, NO_MUSIC, NO_MUSIC]


def test_frame_labels_zero_limit():
    """limit=0 → lista vazia."""
    labels = frame_labels([(0.0, 10.0, "x")], resolution=1.0, limit=0.0)
    assert labels == []


def test_frame_labels_half_second_resolution():
    """Resolução de 0.5s: centros em 0.25 e 0.75 → ambos dentro de [0, 1)."""
    segs = [(0.0, 1.0, "track_a")]
    labels = frame_labels(segs, resolution=0.5, limit=1.0)
    assert labels == ["track_a", "track_a"]


def test_frame_labels_boundary_edge():
    """Segmento [0, 2): centro do frame 1 está em 1.5 → frame 1 = NO_MUSIC (fora)."""
    segs = [(0.0, 2.0, "track_a")]
    # Com resolution=1.0, limit=3.0 → frames: centro 0.5, 1.5, 2.5
    # Segmento [0, 2): cobre 0.5 e 1.5; NÃO cobre 2.5
    labels = frame_labels(segs, resolution=1.0, limit=3.0)
    assert labels == ["track_a", "track_a", NO_MUSIC]


# ---------------------------------------------------------------------------
# frame_accuracy
# ---------------------------------------------------------------------------

def test_frame_accuracy_perfect():
    assert frame_accuracy(["a", "b", "c"], ["a", "b", "c"]) == 1.0


def test_frame_accuracy_all_wrong():
    assert frame_accuracy(["a", "a", "a"], ["b", "b", "b"]) == 0.0


def test_frame_accuracy_partial():
    result = frame_accuracy(["a", "a", NO_MUSIC], ["a", "b", NO_MUSIC])
    assert result == pytest.approx(2 / 3, rel=1e-4)


def test_frame_accuracy_empty():
    assert frame_accuracy([], []) == 0.0
