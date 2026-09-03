"""Identificação por similaridade de croma (loop-aware, com separação harmônica).

Correlação de Pearson entre croma CQT harmônico contra o catálogo inteiro.

Havia um pré-filtro de onset (top-K por correlação cruzada de envelope antes
do croma) para reduzir custo — removido: medido contra o dataset, ele
descartava a referência correta em ~85% dos casos mesmo quando a consulta era
o próprio áudio indexado (ranqueia por "quão percussiva é a faixa", não por
similaridade), tornando-se o gargalo dominante do método em vez de uma
otimização de busca.
"""

from __future__ import annotations

import warnings
from pathlib import Path

from tqdm import tqdm

import librosa
import numpy as np

from mirbench.audio import slice_waveform

SNIPPET_SEC = 60.0
MIN_REF_SEC = 1.0
N_PHASES = 8

UNKNOWN_LABEL = "unknown"


def _to_chroma(y: np.ndarray, sr: int) -> np.ndarray:
    """Croma CQT do conteúdo harmônico de `y`. Isolado para ser cacheado por
    referência/segmento — cada waveform só precisa passar por HPSS + CQT uma
    vez, mesmo comparado contra múltiplos candidatos do outro lado."""
    warnings.filterwarnings("ignore")
    return librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y), sr=sr)


def _chroma_pearson_loop(cr: np.ndarray, cs: np.ndarray) -> float:
    """Pearson entre dois cromas CQT já computados (`_to_chroma`); testa
    múltiplas fases do primeiro (referência) para lidar com faixas em loop
    mais curtas que o segundo (trecho consultado)."""
    t_ref, t_seg = cr.shape[1], cs.shape[1]

    if t_ref >= t_seg:
        r = np.corrcoef(cr[:, :t_seg].ravel(), cs.ravel())[0, 1]
        return float(0.0 if np.isnan(r) else r)

    cr_tiled = np.tile(cr, int(np.ceil(t_seg / t_ref)) + 1)
    step = max(1, t_ref // N_PHASES)
    best_r = 0.0
    for phase in range(0, t_ref, step):
        window = cr_tiled[:, phase:phase + t_seg]
        if window.shape[1] < t_seg:
            break
        r = np.corrcoef(window.ravel(), cs.ravel())[0, 1]
        if not np.isnan(r):
            best_r = max(best_r, r)
    return best_r


def _load_references(references_dir: Path, sr: int) -> dict[str, np.ndarray]:
    """Croma CQT harmônico de cada referência, já computado — cada faixa do
    catálogo é comparada contra vários trechos de consulta ao longo do item,
    então HPSS + CQT rodam uma vez por referência aqui, não uma vez por par
    (referência, trecho)."""
    refs: dict[str, np.ndarray] = {}
    for path in sorted(references_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            if librosa.get_duration(path=str(path)) < MIN_REF_SEC:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y, _ = librosa.load(str(path), sr=sr, mono=True, duration=SNIPPET_SEC)
            y_trim, _ = librosa.effects.trim(y, top_db=20)
            if len(y_trim) < sr:
                continue
            refs[path.name] = _to_chroma(y_trim, sr)
        except Exception:
            continue
    return refs


def identify_chroma(
    y: np.ndarray,
    sr: int,
    segments: list[tuple[float, float]],
    references_dir: Path,
) -> list[tuple[str, float]]:
    """
    Reconhece cada trecho de `segments` por correlação de Pearson entre croma
    CQT harmônico (loop-aware) contra o catálogo inteiro em `references_dir`.
    Devolve `(rótulo, confidence)` por trecho, na mesma ordem recebida — a
    confidence é o próprio coeficiente de Pearson do candidato escolhido.
    """
    references_dir = Path(references_dir)
    refs = _load_references(references_dir, sr)
    tqdm.write(f"Current references_dir {references_dir}")

    predictions: list[tuple[str, float]] = []
    for start, end in tqdm(segments):
        seg = slice_waveform(y, sr, start, end)
        if len(seg) < sr or not refs:
            predictions.append((UNKNOWN_LABEL, 0.0))
            continue

        cs = _to_chroma(seg, sr)
        chroma_scores = {name: _chroma_pearson_loop(cr, cs) for name, cr in refs.items()}
        best = max(chroma_scores, key=chroma_scores.__getitem__)
        predictions.append((best, float(chroma_scores[best])))

    return predictions
