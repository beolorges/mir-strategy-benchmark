"""Segmentação de grade fixa: janelas de tamanho constante, sem análise de conteúdo.

Corta o áudio inteiro em trechos de `window_sec` segundos a partir de 0 — sem
detecção de silêncio, sem novidade espectral, sem filtro de duração mínima. O
último trecho é mantido mesmo quando mais curto que `window_sec` (a duração do
áudio raramente é múltiplo exato da janela).

É o segmentador mais simples possível: serve de linha de base e de par para
benchmarks de pipeline em que a segmentação não deve introduzir nenhuma decisão
(ex.: isolar o efeito de um identificador).
"""

from __future__ import annotations

import numpy as np

WINDOW_SEC = 10.0
_EPS = 1e-6


def segment_fixed_grid(
    y: np.ndarray, sr: int, window_sec: float = WINDOW_SEC
) -> list[tuple[float, float]]:
    """Janelas de `window_sec`s cobrindo [0, len(y)/sr]. O último trecho parcial
    é mantido; um trecho de duração ~0 no fim (áudio múltiplo exato da janela)
    não é emitido."""
    total = len(y) / sr
    segments: list[tuple[float, float]] = []
    start = 0.0
    while start < total - _EPS:
        end = min(start + window_sec, total)
        segments.append((start, end))
        start += window_sec
    return segments
