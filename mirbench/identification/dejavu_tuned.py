"""Identificação por fingerprinting com Dejavu ajustado para trilhas de jogos.

Mesma lógica de `identify_dejavu`, com três constantes de fingerprint alteradas
conforme https://github.com/FelipeMarra/dataset-v2m-4-gameplay-videos-v1#tuning-dejavu
(`DEFAULT_FAN_VALUE` 15→10, `DEFAULT_AMP_MIN` →7, `PEAK_NEIGHBORHOOD_SIZE` 20→7).
O identificador `dejavu` original fica intacto como linha de base.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mirbench.identification.dejavu import identify_dejavu

V2M_TUNING: dict[str, int] = {
    "DEFAULT_FAN_VALUE": 10,
    "DEFAULT_AMP_MIN": 7,
    "PEAK_NEIGHBORHOOD_SIZE": 7,
}


def identify_dejavu_tuned(
    y: np.ndarray,
    sr: int,
    segments: list[tuple[float, float]],
    references_dir: Path,
) -> list[tuple[str, float]]:
    """`identify_dejavu` com as constantes de fingerprint do dataset-v2m."""
    return identify_dejavu(y, sr, segments, references_dir, settings_overrides=V2M_TUNING)
