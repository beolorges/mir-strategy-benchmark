"""Utilitários compartilhados entre métodos de segmentação.

Módulo interno ao pacote `segmentation` — não faz parte da API pública do
mirbench (por isso o `_` no nome do arquivo).
"""

from __future__ import annotations

import librosa
import numpy as np

MIN_MUSIC_SEC = 6.0
MAX_GAP_SEC = 1.0
FRAME_SEC = 0.5
ENERGY_THRESHOLD = 0.03
FLATNESS_THRESHOLD = 0.4


def silence_boundaries(y: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """
    Regiões grosseiras de música, por energia (RMS) e planaridade espectral.

    Portado de `tcc/chords/chords/retrieval/models.py:170-193`
    (`_silence_boundaries`).
    """
    frame_len = int(FRAME_SEC * sr)
    hop = frame_len // 2
    fps = sr / hop
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop)[0]
    flatness = librosa.feature.spectral_flatness(
        y=y, n_fft=frame_len, hop_length=hop)[0]
    energy_norm = rms / (rms.max() + 1e-8)
    music_mask = (energy_norm >= ENERGY_THRESHOLD) & (flatness <= FLATNESS_THRESHOLD)

    gap_frames = int(MAX_GAP_SEC * fps)
    dilated = np.convolve(music_mask.astype(float),
                          np.ones(gap_frames), mode="same") > 0

    segs: list[tuple[float, float]] = []
    in_seg, seg_start = False, 0
    for i, val in enumerate(dilated):
        if val and not in_seg:
            seg_start = i
            in_seg = True
        elif not val and in_seg:
            segs.append((seg_start / fps, i / fps))
            in_seg = False
    if in_seg:
        segs.append((seg_start / fps, len(dilated) / fps))

    return [(s, e) for s, e in segs if (e - s) >= MIN_MUSIC_SEC]
