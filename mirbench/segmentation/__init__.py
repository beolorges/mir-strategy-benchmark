"""Registro de métodos de segmentação.

Cada método recebe (waveform, sample_rate) e devolve uma lista de trechos
(start, end) em segundos. Nenhum método aqui produz rótulo — isso é trabalho da
identificação.

Adicionar um método novo: um arquivo novo neste pacote + uma entrada em SEGMENTERS.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Segmenter = Callable[[np.ndarray, int], list[tuple[float, float]]]

from mirbench.segmentation.energy import segment_energy  # noqa: E402
from mirbench.segmentation.fixed_grid import segment_fixed_grid  # noqa: E402
from mirbench.segmentation.gated_grid import segment_gated_grid  # noqa: E402
from mirbench.segmentation.music_events import segment_music_events  # noqa: E402
from mirbench.segmentation.self_similarity import segment_self_similarity  # noqa: E402

SEGMENTERS: dict[str, Segmenter] = {
    "self_similarity": segment_self_similarity,
    "energy": segment_energy,
    "fixed_grid": segment_fixed_grid,
    "gated_grid": segment_gated_grid,
    "music_events": segment_music_events,
}
