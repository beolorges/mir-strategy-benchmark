"""Features por item, calculadas uma vez e guardadas em disco (npz).

Duas partes por item:
- `gate`: RMS e planaridade espectral (quadros de 0,5 s e 0,25 s). Barata.
- `foote`: croma da componente harmônica, MFCC e batidas. Pesada (~10 GB de memória
  comprometida para 30 min a 44,1 kHz).

Cada parte é gravada de forma atômica (arquivo temporário + rename): se o arquivo existe,
a parte terminou. Isso importa porque o `mirbench` devolve exit 0 mesmo com `MemoryError`.
"""

from __future__ import annotations

import os
from pathlib import Path

import librosa
import numpy as np

from experiments.segmentation_ablation.variants import FOOTE_HOP, GATES, ItemFeatures
from mirbench.audio import SR, extract_audio, load_waveform

PARTS = ("gate", "foote")
DEFAULT_LIMIT_SEC = 1800.0


def effective_limit(segments, limit: float = DEFAULT_LIMIT_SEC) -> float:
    """Mesmo recorte do benchmark: o menor entre `limit` e o fim do último trecho de GT."""
    last_end = max((s.end_time for s in segments), default=0.0)
    return min(limit, last_end) if last_end > 0 else limit


def compute_gate_arrays(y: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """RMS e planaridade espectral, exatamente como `silence_boundaries`, para cada tamanho de quadro."""
    arrays: dict[str, np.ndarray] = {}
    for frame_sec in sorted({spec.frame_sec for spec in GATES.values()}):
        frame_len = int(frame_sec * sr)
        hop = frame_len // 2
        arrays[f"rms_{frame_sec:g}"] = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop)[0]
        arrays[f"flat_{frame_sec:g}"] = librosa.feature.spectral_flatness(y=y, n_fft=frame_len, hop_length=hop)[0]
    return arrays


def compute_foote_arrays(y: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """Croma (da componente harmônica), MFCC e batidas, como em `_foote_novelty_times`."""
    y_harm = librosa.effects.harmonic(y, margin=3)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=FOOTE_HOP)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=FOOTE_HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=FOOTE_HOP)
    return {"chroma": chroma, "mfcc": mfcc, "beats": np.asarray(beats, dtype=np.int64)}


def cache_file(cache_dir: str | Path, item_id: str, part: str) -> Path:
    return Path(cache_dir) / f"{item_id}.{part}.npz"


def save_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, path)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def build_item_cache(item, cache_dir: str | Path, parts: tuple[str, ...] = PARTS,
                     limit: float = DEFAULT_LIMIT_SEC, force: bool = False) -> list[str]:
    """Calcula e grava as partes que faltam. Devolve as partes que foram (re)calculadas."""
    todo = [p for p in parts if force or not cache_file(cache_dir, item.item_id, p).exists()]
    if not todo:
        return []
    effective = effective_limit(item.ground_truth().segments, limit)
    y = load_waveform(extract_audio(item.video_path), sr=SR, duration=effective)
    for part in todo:
        arrays = compute_gate_arrays(y, SR) if part == "gate" else compute_foote_arrays(y, SR)
        arrays["effective_limit"] = np.array(effective)
        save_arrays(cache_file(cache_dir, item.item_id, part), arrays)
    return todo


def item_features_from_arrays(gate: dict[str, np.ndarray], foote: dict[str, np.ndarray] | None,
                              sr: int = SR) -> ItemFeatures:
    gate_only = {k: v for k, v in gate.items() if k != "effective_limit"}
    foote = foote or {}
    return ItemFeatures(sr, gate_only, foote.get("chroma"), foote.get("mfcc"), foote.get("beats"))


def load_item_features(cache_dir: str | Path, item_id: str, need_foote: bool = True) -> tuple[ItemFeatures, float]:
    """`(ItemFeatures, limite efetivo)` a partir do cache."""
    gate = load_arrays(cache_file(cache_dir, item_id, "gate"))
    limit = float(gate["effective_limit"])
    foote = load_arrays(cache_file(cache_dir, item_id, "foote")) if need_foote else None
    return item_features_from_arrays(gate, foote), limit
