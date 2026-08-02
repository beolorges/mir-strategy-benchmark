"""Registro de métodos de identificação (query-by-example).

Cada método recebe (waveform do vídeo, sample_rate, lista de trechos (start, end),
diretório de referências) e devolve uma lista de nomes de arquivo — um rótulo por
trecho, na mesma ordem. Não reordena, não mescla, não descarta trechos.

Adicionar um método novo: um arquivo novo neste pacote + uma entrada em IDENTIFIERS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

Identifier = Callable[[np.ndarray, int, list[tuple[float, float]], Path], list[str]]

from mirbench.identification.dejavu import identify_dejavu  # noqa: E402

IDENTIFIERS: dict[str, Identifier] = {
    "dejavu": identify_dejavu,
}
