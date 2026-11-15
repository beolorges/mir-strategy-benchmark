"""Grade fixa com lacuna nos silêncios: janelas de 10 s só dentro das regiões de música.

Compõe os dois segmentadores mais simples: o gate de energia/planaridade de `energy` acha as regiões de música e,
dentro de cada uma, o áudio é cortado em janelas de `window_sec` segundos a partir do início da região. Onde o gate
não vê música, **não há trecho**: o silêncio fica sem cobertura em vez de receber o rótulo de uma faixa, como na
`fixed_grid`. Nenhuma análise de troca de faixa.

Regra da sobra de cada região (decisão de corte, não pós-processamento dos trechos): com `k = região // window_sec` janelas
inteiras e sobra `r`, a sobra vira uma janela própria se `r >= window_sec / 2`; senão é incorporada à última janela
(que passa a ter entre `window_sec` e 1,5 `window_sec`). Região mais curta que `window_sec` vira uma janela só.
Assim nenhuma janela tem menos de metade da janela nominal, a não ser a região inteira quando ela é mais curta.

Motivação: com classificador perfeito, a grade pura alcança `frame_accuracy` 0,840 (só nomeando faixas) porque rotula
12,4% do tempo que não tem música; com este gate o teto sobe para 0,888 (ver `experiments/segmentation_ablation/ceiling_table.py`).
"""

from __future__ import annotations

import numpy as np

from mirbench.segmentation._common import silence_boundaries

WINDOW_SEC = 10.0
_EPS = 1e-6


def split_region(start: float, end: float, window_sec: float = WINDOW_SEC) -> list[tuple[float, float]]:
    """Janelas de `window_sec` s a partir de `start`, com a regra da sobra descrita no módulo."""
    length = end - start
    full = int((length + _EPS) // window_sec)
    if full == 0:
        return [(start, end)]
    remainder = length - full * window_sec
    cuts = [start + i * window_sec for i in range(full)]
    ends = [c + window_sec for c in cuts]
    if remainder >= window_sec / 2 - _EPS:
        cuts.append(start + full * window_sec)
        ends.append(end)
    else:
        ends[-1] = end
    return list(zip(cuts, ends))


def segment_gated_grid(y: np.ndarray, sr: int, window_sec: float = WINDOW_SEC) -> list[tuple[float, float]]:
    """Janelas de `window_sec` s dentro de cada região de música do gate de energia; silêncio sem trecho."""
    segments: list[tuple[float, float]] = []
    for start, end in silence_boundaries(y, sr):
        segments.extend(split_region(start, end, window_sec))
    return segments
