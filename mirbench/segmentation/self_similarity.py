"""Segmentação por auto-similaridade (Método A).

Duas etapas, portadas de `tcc/chords/chords/retrieval/models.py`:

1. Gate de energia/planaridade espectral acha as regiões musicais grosseiras
   (silêncio vs. música), com dilatação de pequenos gaps.
2. Dentro de cada região, picos da função de novidade de Foote sobre a matriz de
   auto-similaridade de croma (sincronizada por batida) cortam trocas de música.

Nenhum pós-processamento é aplicado depois — a saída é exatamente os trechos
encontrados, sem merges.
"""

from __future__ import annotations

import warnings

import librosa
import numpy as np
from scipy.ndimage import convolve as ndimage_convolve
from scipy.signal import find_peaks

from mirbench.segmentation._common import MIN_MUSIC_SEC, silence_boundaries

# ── Fase 2 — novidade de Foote sobre croma sincronizado por batida ────────────
NOVELTY_HOP = 2048
NOVELTY_KERNEL_SEC = 4.0
NOVELTY_THRESHOLD = 0.35
NOVELTY_MAX_BEATS = 3000


def _foote_novelty_times(y: np.ndarray, sr: int) -> list[float]:
    """Tempos (em segundos) dos picos de novidade de Foote no croma sincronizado."""
    warnings.filterwarnings("ignore")
    y_harm = librosa.effects.harmonic(y, margin=3)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=NOVELTY_HOP)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=NOVELTY_HOP)
    if len(beats) < 8:
        return []
    if len(beats) > NOVELTY_MAX_BEATS:
        beats = beats[::len(beats) // NOVELTY_MAX_BEATS]

    beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=NOVELTY_HOP)
    chroma_sync = librosa.util.sync(chroma, beats, aggregate=np.median)
    norms = np.linalg.norm(chroma_sync, axis=0, keepdims=True) + 1e-8
    normalized = (chroma_sync / norms).T
    similarity = normalized @ normalized.T

    beats_per_sec = len(beats) / (beat_times[-1] - beat_times[0] + 1e-8)
    k = max(2, int(NOVELTY_KERNEL_SEC * beats_per_sec))
    kernel = np.block([[np.ones((k, k)), -np.ones((k, k))],
                       [-np.ones((k, k)), np.ones((k, k))]])
    convolved = ndimage_convolve(similarity, kernel, mode="constant", cval=0.0)
    novelty = np.maximum(np.diag(convolved), 0.0)
    if novelty.max() == 0:
        return []
    novelty /= novelty.max()

    min_dist = max(1, int(MIN_MUSIC_SEC * beats_per_sec))
    peaks, _ = find_peaks(novelty, height=NOVELTY_THRESHOLD, distance=min_dist)
    return [float(beat_times[p]) for p in peaks if p < len(beat_times)]


def segment_self_similarity(y: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """
    Trocas de música por auto-similaridade: energia/planaridade para as regiões
    grosseiras, novidade de Foote sobre o croma para as trocas dentro delas.
    """
    coarse = silence_boundaries(y, sr)
    novelty_times = _foote_novelty_times(y, sr)

    segments: list[tuple[float, float]] = []
    for start, end in coarse:
        splits = sorted(t for t in novelty_times if start < t < end)
        for seg_start, seg_end in zip([start] + splits, splits + [end]):
            if (seg_end - seg_start) >= MIN_MUSIC_SEC:
                segments.append((seg_start, seg_end))
    return segments
