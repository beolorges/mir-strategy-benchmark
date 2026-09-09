"""Registro de métodos de identificação (query-by-example).

Cada método recebe (waveform do vídeo, sample_rate, lista de trechos (start, end),
diretório de referências) e devolve uma lista de `(rótulo, confidence)` — um par por
trecho, na mesma ordem. `confidence` é `None` quando o método não produz uma medida
de confiança; a escala e o significado variam por método. Não reordena, não mescla,
não descarta trechos.

Adicionar um método novo: um arquivo novo neste pacote + uma entrada em IDENTIFIERS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

Prediction = tuple[str, "float | None"]
Identifier = Callable[[np.ndarray, int, list[tuple[float, float]], Path], list[Prediction]]

from mirbench.identification.chroma import identify_chroma  # noqa: E402
from mirbench.identification.dejavu import identify_dejavu  # noqa: E402
from mirbench.identification.dejavu_tuned import identify_dejavu_tuned  # noqa: E402
from mirbench.identification.encodec import identify_encodec  # noqa: E402
from mirbench.identification.imagebind import identify_imagebind  # noqa: E402
from mirbench.identification.nmfp import identify_nmfp  # noqa: E402

IDENTIFIERS: dict[str, Identifier] = {
    "dejavu": identify_dejavu,
    "dejavu_tuned": identify_dejavu_tuned,
    "chroma": identify_chroma,
    "encodec": identify_encodec,
    "imagebind": identify_imagebind,
    "nmfp": identify_nmfp,
}
