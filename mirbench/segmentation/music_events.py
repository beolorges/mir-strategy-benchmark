"""Segmentação de eventos musicais via separação de fontes + silêncio + PANNs.

Pipeline (OSSL, arXiv:2506.12573, Secção 3.1):
  1. separate_music_stem  — extrai stem de música (BandIt Plus, extra ossl).
  2. _silence_removal     — detecta regiões não-silenciosas (janela 20ms, step 20ms,
                            threshold baseado em percentil de energia, lógica análoga
                            ao pyAudioAnalysis.audioSegmentation.silence_removal
                            com weight=0.2).
  3. _merge_gaps          — mescla regiões ativas com gap ≤ _MAX_SILENCE_SEC.
  4. Filtro de duração    — descarta clips < _MIN_CLIP_SEC.
  5. PANNs Cnn14          — descarta clips com P(Music | AudioSet) < _MUSIC_PROB.

Requer o extra ``ossl`` e a variável ``MIRBENCH_MSS_DIR``. Chamadas a PANNs usam
CPU (o ambiente de produção não tem GPU; mesma decisão do imagebind.py).
"""

from __future__ import annotations

import pathlib
import urllib.request
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass

# ── constantes (OSSL arXiv:2506.12573, Secção 3.1) ───────────────────────────
_WIN             = 0.02   # 20 ms — janela de análise de energia por frame
_STEP            = 0.02   # 20 ms — passo entre frames (contínuo, sem sobreposição)
_WEIGHT          = 0.2    # fator de threshold: w*Ehigh + (1-w)*Elow
_MIN_CLIP_SEC    = 10.0   # duração mínima de um clip musical
_MAX_SILENCE_SEC = 1.0    # gap máximo mesclável entre regiões ativas
_MUSIC_PROB      = 0.3    # limiar de P(Music) no AudioSet (Cnn14)

_PANNS_SR       = 32_000  # sample rate nativo do Cnn14
_PANNS_CKPT_URL = (
    "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
)

# cache de módulo — inicializado uma vez, reutilizado nas chamadas seguintes
_panns_model = None


# ── utilidades privadas ───────────────────────────────────────────────────────

def _ensure_panns_checkpoint() -> pathlib.Path:
    """Baixa o checkpoint Cnn14 para ~/panns_data/ se ainda não existir."""
    ckpt = pathlib.Path.home() / "panns_data" / "Cnn14_mAP=0.431.pth"
    if not ckpt.exists() or ckpt.stat().st_size < int(3e8):
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        print(f"[music_events] Baixando PANNs checkpoint → {ckpt}")
        urllib.request.urlretrieve(_PANNS_CKPT_URL, ckpt)
    return ckpt


def _load_panns():
    global _panns_model
    if _panns_model is not None:
        return _panns_model

    ckpt = _ensure_panns_checkpoint()

    import torch
    from panns_inference import AudioTagging
    _panns_model = AudioTagging(checkpoint_path=str(ckpt), device="cpu")
    return _panns_model


def _silence_removal(
    y: np.ndarray,
    sr: int,
    win: float = _WIN,
    step: float = _STEP,
    weight: float = _WEIGHT,
) -> list[tuple[float, float]]:
    """Retorna regiões ativas (não-silenciosas) como lista de (start, end) em segundos.

    Algoritmo: energia por frame → threshold = weight*Ehigh + (1-weight)*Elow, onde
    Elow é a média do decil inferior e Ehigh a do decil superior das energias por frame.
    É a mesma lógica do pyAudioAnalysis.silence_removal (parâmetros do paper OSSL).
    """
    win_s  = max(1, int(win  * sr))
    step_s = max(1, int(step * sr))
    if len(y) < win_s:
        return []

    n_frames = (len(y) - win_s) // step_s + 1
    energy = np.array([
        float(np.sum(y[i * step_s : i * step_s + win_s] ** 2))
        for i in range(n_frames)
    ])

    sorted_e = np.sort(energy)
    n10 = max(1, len(sorted_e) // 10)
    e_low  = float(np.mean(sorted_e[:n10]))
    e_high = float(np.mean(sorted_e[-n10:]))
    threshold = weight * e_high + (1.0 - weight) * e_low

    active = energy > threshold

    regions: list[tuple[float, float]] = []
    in_seg = False
    start_frame = 0
    for i, a in enumerate(active):
        if a and not in_seg:
            start_frame = i
            in_seg = True
        elif not a and in_seg:
            regions.append((start_frame * step, i * step))
            in_seg = False
    if in_seg:
        regions.append((start_frame * step, n_frames * step))

    return regions


def _merge_gaps(
    regions: list[tuple[float, float]],
    max_gap: float,
) -> list[tuple[float, float]]:
    """Mescla regiões adjacentes cujo gap não ultrapassa `max_gap` segundos."""
    if not regions:
        return []
    merged = [list(regions[0])]
    for start, end in regions[1:]:
        if start - merged[-1][1] <= max_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def _music_prob(y_clip: np.ndarray, sr: int) -> float:
    """P(Music) via PANNs Cnn14 (AudioSet label 137 = 'Music')."""
    import librosa, torch

    model = _load_panns()
    y32 = librosa.resample(y_clip, orig_sr=sr, target_sr=_PANNS_SR)
    audio_tensor = torch.tensor(y32[np.newaxis, :], dtype=torch.float32)
    clipwise, _ = model.inference(audio_tensor)
    return float(clipwise[0, 137])


# ── interface pública ─────────────────────────────────────────────────────────

def segment_music_events(y: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """Segmenta eventos musicais no waveform `y`.

    Requer o extra ``ossl`` (``MIRBENCH_MSS_DIR`` configurado).

    Retorna lista de (start, end) em segundos; pode ser vazia se nenhum clip
    passar pelos filtros de duração/silêncio/PANNs.
    """
    from mirbench.preprocessing.source_separation import separate_music_stem

    music_stem = separate_music_stem(y, sr)

    raw_regions = _silence_removal(music_stem, sr)
    merged      = _merge_gaps(raw_regions, _MAX_SILENCE_SEC)
    long_clips  = [(s, e) for s, e in merged if (e - s) >= _MIN_CLIP_SEC]

    segments: list[tuple[float, float]] = []
    for start, end in long_clips:
        start_sample = int(start * sr)
        end_sample   = int(end   * sr)
        clip         = music_stem[start_sample:end_sample]
        if _music_prob(clip, sr) >= _MUSIC_PROB:
            segments.append((start, end))

    return segments
