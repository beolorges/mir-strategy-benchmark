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

SEGMENTERS: dict[str, Segmenter] = {}
