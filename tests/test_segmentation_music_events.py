"""Testes do segmentador music_events.

Marcados `ossl`: pulados se MIRBENCH_MSS_DIR não estiver definido.

As funções de separação de fontes e PANNs são monkeypatchadas para que os
testes rodem em milissegundos sem precisar de GPU, modelos ou do MSST.
"""

import os

import numpy as np
import pytest

ossl = pytest.mark.skipif(
    not os.environ.get("MIRBENCH_MSS_DIR"),
    reason="MIRBENCH_MSS_DIR não definido (extra ossl não configurado)",
)

SR = 16_000


def _sine(freq: float, sec: float, sr: int = SR, amp: float = 0.5) -> np.ndarray:
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _silence(sec: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(sr * sec), dtype=np.float32)


# ── helpers de monkeypatching ─────────────────────────────────────────────────

def _patch_separation(monkeypatch, passthrough: bool = True):
    """Faz separate_music_stem devolver o áudio de entrada (identidade)."""
    import mirbench.segmentation.music_events as me
    if passthrough:
        monkeypatch.setattr(
            "mirbench.segmentation.music_events.separate_music_stem",
            lambda y, sr: y,
        )


def _patch_panns(monkeypatch, prob: float):
    """Faz _music_prob devolver sempre `prob`."""
    import mirbench.segmentation.music_events as me
    monkeypatch.setattr(me, "_music_prob", lambda y, sr: prob)


# ── testes de _silence_removal ────────────────────────────────────────────────

@ossl
def test_silence_removal_active_region():
    """Região ativa deve ser detectada quando há sinal de amplitude real."""
    from mirbench.segmentation.music_events import _silence_removal

    y = _sine(440.0, 30.0)
    regions = _silence_removal(y, SR)
    assert len(regions) >= 1
    start, end = regions[0]
    assert start >= 0.0
    assert end <= 30.0 + 1.0  # pequena margem de arredondamento de frame


@ossl
def test_silence_removal_silent_input():
    """Sinal zero não deve gerar nenhuma região ativa."""
    from mirbench.segmentation.music_events import _silence_removal

    y = _silence(5.0)
    regions = _silence_removal(y, SR)
    assert regions == []


@ossl
def test_silence_removal_splits_at_silence():
    """Silêncio separando dois sinais deve gerar duas regiões distintas."""
    from mirbench.segmentation.music_events import _silence_removal

    y = np.concatenate([_sine(440.0, 3.0), _silence(2.0), _sine(880.0, 3.0)])
    regions = _silence_removal(y, SR)
    assert len(regions) == 2, f"esperava 2 regiões, obteve {regions}"


# ── testes de _merge_gaps ─────────────────────────────────────────────────────

@ossl
def test_merge_gaps_merges_close_regions():
    """Gaps menores que max_gap devem ser fundidos."""
    from mirbench.segmentation.music_events import _merge_gaps

    regions = [(0.0, 5.0), (5.5, 10.0)]  # gap = 0.5s
    merged = _merge_gaps(regions, max_gap=1.0)
    assert merged == [(0.0, 10.0)]


@ossl
def test_merge_gaps_keeps_wide_gap():
    """Gap maior que max_gap deve manter as regiões separadas."""
    from mirbench.segmentation.music_events import _merge_gaps

    regions = [(0.0, 5.0), (7.0, 12.0)]  # gap = 2.0s
    merged = _merge_gaps(regions, max_gap=1.0)
    assert len(merged) == 2


@ossl
def test_merge_gaps_empty():
    from mirbench.segmentation.music_events import _merge_gaps

    assert _merge_gaps([], max_gap=1.0) == []


# ── testes de segment_music_events ───────────────────────────────────────────

@ossl
def test_segment_music_events_returns_long_music_clips(monkeypatch):
    """Clips longos com P(Music) alto devem ser retornados."""
    _patch_separation(monkeypatch)
    _patch_panns(monkeypatch, prob=0.9)

    import mirbench.segmentation.music_events as me
    monkeypatch.setattr(
        "mirbench.segmentation.music_events.separate_music_stem",
        lambda y, sr: y,
    )

    y = _sine(440.0, 60.0)
    segs = me.segment_music_events(y, SR)
    assert len(segs) >= 1
    for start, end in segs:
        assert end - start >= me._MIN_CLIP_SEC


@ossl
def test_segment_music_events_filters_short_clips(monkeypatch):
    """Clips < _MIN_CLIP_SEC devem ser descartados mesmo com PANNs alto."""
    _patch_panns(monkeypatch, prob=1.0)

    import mirbench.segmentation.music_events as me
    monkeypatch.setattr(
        "mirbench.segmentation.music_events.separate_music_stem",
        lambda y, sr: y,
    )

    # 5s de sinal — abaixo do mínimo de 10s
    y = _sine(440.0, 5.0)
    segs = me.segment_music_events(y, SR)
    assert segs == []


@ossl
def test_segment_music_events_filters_low_panns(monkeypatch):
    """Clips com P(Music) < _MUSIC_PROB devem ser descartados."""
    import mirbench.segmentation.music_events as me
    monkeypatch.setattr(
        "mirbench.segmentation.music_events.separate_music_stem",
        lambda y, sr: y,
    )
    _patch_panns(monkeypatch, prob=0.0)

    y = _sine(440.0, 30.0)
    segs = me.segment_music_events(y, SR)
    assert segs == []


@ossl
def test_segment_music_events_empty_input(monkeypatch):
    """Entrada vazia não deve levantar exceção — deve retornar lista vazia."""
    import mirbench.segmentation.music_events as me
    monkeypatch.setattr(
        "mirbench.segmentation.music_events.separate_music_stem",
        lambda y, sr: y,
    )
    _patch_panns(monkeypatch, prob=0.9)

    segs = me.segment_music_events(np.array([], dtype=np.float32), SR)
    assert segs == []


@ossl
def test_segment_music_events_registered_in_segmenters():
    """music_events deve estar registrado em SEGMENTERS."""
    from mirbench.segmentation import SEGMENTERS

    assert "music_events" in SEGMENTERS


@ossl
def test_segment_music_events_returns_list_of_tuples(monkeypatch):
    """Tipo de retorno deve ser list[tuple[float, float]]."""
    import mirbench.segmentation.music_events as me
    monkeypatch.setattr(
        "mirbench.segmentation.music_events.separate_music_stem",
        lambda y, sr: y,
    )
    _patch_panns(monkeypatch, prob=0.9)

    y = _sine(440.0, 30.0)
    segs = me.segment_music_events(y, SR)
    assert isinstance(segs, list)
    for item in segs:
        assert isinstance(item, tuple) and len(item) == 2
        start, end = item
        assert isinstance(start, float)
        assert isinstance(end, float)
        assert start < end
