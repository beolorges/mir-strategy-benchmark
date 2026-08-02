"""Identificação por similaridade de croma (loop-aware, com separação harmônica).

Porta `_chroma_pearson_loop` e o pré-filtro de onset da Fase 2 do TCC
(`tcc/chords/chords/retrieval/models.py:90-153,309-336`). O pré-filtro de
onset reduz o catálogo a um top-K por correlação de onset antes do croma
(mais caro) — não é pós-processamento de fusão de trechos, é otimização de
busca, por isso fica ligado por padrão (reproduz a Fase 2 do TCC) e pode ser
desligado para medir o croma puro contra o catálogo inteiro.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import librosa
import numpy as np

from mirbench.audio import slice_waveform

SNIPPET_SEC = 15.0
MIN_REF_SEC = 1.0
TOP_K = 5
N_PHASES = 8

UNKNOWN_LABEL = "unknown"


def _znorm(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8)


def _fft_correlate(target: np.ndarray, ref: np.ndarray) -> np.ndarray:
    n = 1 << (len(target) + len(ref) - 1).bit_length()
    return np.fft.irfft(
        np.fft.rfft(target, n) * np.fft.rfft(ref[::-1], n), n
    )[:len(target) - len(ref) + 1]


def _onset_score(ref_env: np.ndarray, seg_env: np.ndarray) -> float:
    nr, ns = len(ref_env), len(seg_env)
    corr = _fft_correlate(seg_env, ref_env) if nr <= ns else _fft_correlate(ref_env, seg_env)
    return float(np.max(corr)) / nr


def _chroma_pearson_loop(y_ref: np.ndarray, y_seg: np.ndarray, sr: int) -> float:
    """Pearson entre croma CQT harmônico; testa múltiplas fases da referência
    para lidar com faixas em loop mais curtas que o trecho consultado."""
    warnings.filterwarnings("ignore")
    h_ref = librosa.effects.harmonic(y_ref)
    h_seg = librosa.effects.harmonic(y_seg)
    cr = librosa.feature.chroma_cqt(y=h_ref, sr=sr)
    cs = librosa.feature.chroma_cqt(y=h_seg, sr=sr)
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


def _load_references(references_dir: Path, sr: int) -> dict[str, dict]:
    refs: dict[str, dict] = {}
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
            refs[path.name] = {
                "onset": _znorm(librosa.onset.onset_strength(y=y_trim, sr=sr)),
                "audio": y_trim,
            }
        except Exception:
            continue
    return refs


def identify_chroma(
    y: np.ndarray,
    sr: int,
    segments: list[tuple[float, float]],
    references_dir: Path,
    prefilter: str = "onset",
    top_k: int = TOP_K,
) -> list[tuple[str, float]]:
    """
    Reconhece cada trecho de `segments` por correlação de Pearson entre croma
    CQT harmônico (loop-aware) contra o catálogo em `references_dir`. Devolve
    `(rótulo, confidence)` por trecho, na mesma ordem recebida — a confidence
    é o próprio coeficiente de Pearson do candidato escolhido.

    `prefilter="onset"` (default): reduz o catálogo a `top_k` candidatos por
    correlação de onset antes do croma. `prefilter="none"`: croma contra o
    catálogo inteiro.
    """
    references_dir = Path(references_dir)
    refs = _load_references(references_dir, sr)

    predictions: list[tuple[str, float]] = []
    for start, end in segments:
        seg = slice_waveform(y, sr, start, end)
        if len(seg) < sr or not refs:
            predictions.append((UNKNOWN_LABEL, 0.0))
            continue

        if prefilter == "onset":
            seg_env = _znorm(librosa.onset.onset_strength(y=seg, sr=sr))
            onset_scores = {name: _onset_score(ref["onset"], seg_env) for name, ref in refs.items()}
            candidates = sorted(onset_scores, key=onset_scores.__getitem__, reverse=True)[:top_k]
        elif prefilter == "none":
            candidates = list(refs)
        else:
            raise ValueError(f"prefilter desconhecido: {prefilter!r} (use 'onset' ou 'none')")

        chroma_scores = {name: _chroma_pearson_loop(refs[name]["audio"], seg, sr) for name in candidates}
        best = max(chroma_scores, key=chroma_scores.__getitem__)
        predictions.append((best, float(chroma_scores[best])))

    return predictions
