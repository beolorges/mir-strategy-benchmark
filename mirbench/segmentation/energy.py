"""Segmentação por energia (Método B — ablação de A).

Só a Fase 1 do Método A (`self_similarity.py`): gate de energia/planaridade
espectral pra achar regiões musicais grosseiras, sem a novidade de Foote sobre
o croma. Serve para medir isoladamente o quanto a auto-similaridade contribui
para a qualidade da segmentação — o Método A com essa segunda etapa removida.

Portado de `tcc/chords/chords/retrieval/models.py:340-364` (`run_model_d`, que
usa só `_silence_boundaries` como segmentador antes de classificar).
"""

from __future__ import annotations

import numpy as np

from mirbench.segmentation._common import silence_boundaries


def segment_energy(y: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """Trocas de música só por energia/planaridade — sem auto-similaridade."""
    return silence_boundaries(y, sr)
