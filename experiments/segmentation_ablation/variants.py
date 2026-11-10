"""Variantes do segmentador (gate de energia + novidade de Foote) a partir de features em cache.

`SegConfig()` (o padrão) reproduz `mirbench.segmentation.self_similarity`; `kernel="off"`
reproduz `energy`. As outras opções são os eixos da ablação (ver a spec).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from itertools import product

import librosa
import numpy as np
from scipy.ndimage import binary_closing, median_filter
from scipy.signal import find_peaks

ENERGY_THRESHOLD = 0.03
FLATNESS_THRESHOLD = 0.4
MAX_GAP_SEC = 1.0
NOVELTY_THRESHOLD = 0.35
NOVELTY_MAX_BEATS = 3000
ADAPTIVE_WINDOW_SEC = 20.0
ADAPTIVE_DELTA = 0.1
FIXED_FRAME_SEC = 0.5
FOOTE_HOP = 2048


@dataclass(frozen=True)
class GateSpec:
    frame_sec: float
    closing: bool
    min_sec: float


GATES: dict[str, GateSpec] = {
    "G0": GateSpec(0.5, False, 6.0),   # baseline: dilatação assimétrica, mínimo 6 s
    "G1": GateSpec(0.5, True, 6.0),    # fechamento morfológico: não desloca as bordas
    "G2": GateSpec(0.5, True, 3.0),
    "G3": GateSpec(0.5, True, 2.0),
    "G4": GateSpec(0.25, True, 6.0),
}
KERNEL_SEC: dict[str, float] = {"2": 2.0, "4": 4.0, "8": 8.0, "16": 16.0, "24": 24.0, "32": 32.0}
PEAKS: dict[str, tuple[str, float]] = {
    "P0": ("global", 6.0),    # baseline
    "P1": ("global", 3.0),
    "P2": ("adaptive", 6.0),
    "P3": ("adaptive", 3.0),
}


@dataclass(frozen=True)
class SegConfig:
    gate: str = "G0"
    kernel: str = "4"          # "2" | "4" | "8" | "16" | "ms" | "off" (sem Foote = `energy`)
    taper: str = "none"        # "none" | "gauss"
    feature: str = "chroma"    # "chroma" | "mfcc" | "both"
    axis: str = "beat"         # "beat" | "fixed"
    peaks: str = "P0"


BASELINE = SegConfig()


def complexity(cfg: SegConfig) -> int:
    """Quantos campos diferem do baseline (desempate da validação: a configuração mais simples)."""
    return sum(getattr(cfg, f.name) != getattr(BASELINE, f.name) for f in fields(cfg))


def grid() -> list[SegConfig]:
    """A grade fatorial da spec (5 x 5 x 2 x 3 x 2 x 4 = 1.200 configurações)."""
    return [
        SegConfig(g, k, t, f, a, p)
        for g, k, t, f, a, p in product(
            GATES, ("2", "4", "8", "16", "ms"), ("none", "gauss"),
            ("chroma", "mfcc", "both"), ("beat", "fixed"), PEAKS,
        )
    ]


def grid_round2() -> list[SegConfig]:
    """Grade exploratória da rodada 2 (3 x 3 x 2 x 3 x 2 x 2 = 216 configurações), escolhida depois da rodada 1."""
    return [
        SegConfig(g, k, t, f, a, p)
        for g, k, t, f, a, p in product(
            ("G0", "G1", "G2"), ("16", "24", "32"), ("none", "gauss"),
            ("chroma", "mfcc", "both"), ("beat", "fixed"), ("P0", "P1"),
        )
    ]


def gate_regions(rms: np.ndarray, flatness: np.ndarray, sr: int, spec: GateSpec) -> list[tuple[float, float]]:
    """Regiões de música por energia (RMS) e planaridade. G0 replica `silence_boundaries`."""
    frame_len = int(spec.frame_sec * sr)
    hop = frame_len // 2
    fps = sr / hop
    energy_norm = rms / (rms.max() + 1e-8)
    music = (energy_norm >= ENERGY_THRESHOLD) & (flatness <= FLATNESS_THRESHOLD)

    gap_frames = int(MAX_GAP_SEC * fps)
    if spec.closing:
        padded = np.pad(music, gap_frames, mode="edge")  # borda replicada: o fechamento não come as pontas
        closed = binary_closing(padded, structure=np.ones(gap_frames, dtype=bool))
        filled = closed[gap_frames:-gap_frames]
    else:
        filled = np.convolve(music.astype(float), np.ones(gap_frames), mode="same") > 0

    segs: list[tuple[float, float]] = []
    in_seg, seg_start = False, 0
    for i, val in enumerate(filled):
        if val and not in_seg:
            seg_start, in_seg = i, True
        elif not val and in_seg:
            segs.append((seg_start / fps, i / fps))
            in_seg = False
    if in_seg:
        segs.append((seg_start / fps, len(filled) / fps))
    return [(s, e) for s, e in segs if (e - s) >= spec.min_sec]


def _kernel(k: int, taper: str) -> np.ndarray:
    block = np.block([[np.ones((k, k)), -np.ones((k, k))],
                      [-np.ones((k, k)), np.ones((k, k))]])
    if taper == "none":
        return block
    u = np.arange(2 * k) - (k - 0.5)
    g = np.exp(-(u ** 2) / (2 * (k / 2) ** 2))
    return block * np.outer(g, g)


def novelty_diag(similarity: np.ndarray, k: int, taper: str = "none") -> np.ndarray:
    """Diagonal da convolução da matriz de similaridade com o kernel tabuleiro 2k x 2k.

    Equivale a `np.diag(ndimage.convolve(S, kernel, mode="constant", cval=0))`, mas em
    O(N k^2). O ponto i separa as colunas [i-k+1, i] das colunas [i+1, i+k].
    """
    n = similarity.shape[0]
    kernel = _kernel(k, taper)
    padded = np.pad(similarity, k)
    out = np.empty(n)
    for i in range(n):
        out[i] = np.sum(padded[i + 1:i + 1 + 2 * k, i + 1:i + 1 + 2 * k] * kernel)
    return out


def _cosine_similarity(features: np.ndarray, frames: np.ndarray) -> np.ndarray:
    synced = librosa.util.sync(features, frames, aggregate=np.median)
    unit = (synced / (np.linalg.norm(synced, axis=0, keepdims=True) + 1e-8)).T
    return unit @ unit.T


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)


class ItemFeatures:
    """Features em cache de um item, com memória das curvas já calculadas."""

    def __init__(self, sr: int, gate: dict[str, np.ndarray],
                 chroma: np.ndarray | None = None, mfcc: np.ndarray | None = None,
                 beats: np.ndarray | None = None):
        self.sr = sr
        self._gate = gate            # {"rms_0.5", "flat_0.5", "rms_0.25", "flat_0.25"}
        self._chroma, self._mfcc, self._beats = chroma, mfcc, beats
        self._similarity: dict = {}
        self._times: dict = {}

    def clear_similarity(self) -> None:
        """Descarta as matrizes de similaridade (N x N, dezenas de MB cada); os tempos de pico ficam."""
        self._similarity.clear()

    def _frames(self, axis: str) -> np.ndarray:
        if axis == "fixed":
            step = int(round(FIXED_FRAME_SEC * self.sr / FOOTE_HOP))
            return np.arange(step, self._chroma.shape[1], step)
        beats = self._beats
        if len(beats) > NOVELTY_MAX_BEATS:
            beats = beats[::len(beats) // NOVELTY_MAX_BEATS]
        return beats

    def _similarity_for(self, feature: str, axis: str):
        key = (feature, axis)
        if key not in self._similarity:
            frames = self._frames(axis)
            if len(frames) < 8:
                self._similarity[key] = None
            else:
                times = librosa.frames_to_time(frames, sr=self.sr, hop_length=FOOTE_HOP)
                bps = len(frames) / (times[-1] - times[0] + 1e-8)
                parts = []
                if feature in ("chroma", "both"):
                    parts.append(_cosine_similarity(self._chroma, frames))
                if feature in ("mfcc", "both"):
                    parts.append(_cosine_similarity(_zscore(self._mfcc[1:]), frames))
                self._similarity[key] = (sum(parts) / len(parts), times, bps)
        return self._similarity[key]

    def _novelty(self, sim: np.ndarray, bps: float, kernel: str, taper: str) -> np.ndarray | None:
        def one(seconds: float) -> np.ndarray | None:
            k = max(2, int(seconds * bps))
            nov = np.maximum(novelty_diag(sim, k, taper), 0.0)
            return None if nov.max() == 0 else nov / nov.max()
        if kernel == "ms":
            a, b = one(4.0), one(16.0)
            if a is None or b is None:
                return None
            nov = np.sqrt(a * b)
            return nov / nov.max() if nov.max() > 0 else None
        return one(KERNEL_SEC[kernel])

    def novelty_times(self, cfg: SegConfig) -> list[float]:
        key = (cfg.feature, cfg.axis, cfg.kernel, cfg.taper, cfg.peaks)
        if key in self._times:
            return self._times[key]
        sim = self._similarity_for(cfg.feature, cfg.axis)
        times: list[float] = []
        if sim is not None:
            matrix, beat_times, bps = sim
            nov = self._novelty(matrix, bps, cfg.kernel, cfg.taper)
            if nov is not None:
                mode, min_dist_sec = PEAKS[cfg.peaks]
                if mode == "global":
                    height = NOVELTY_THRESHOLD
                else:
                    window = max(3, int(ADAPTIVE_WINDOW_SEC * bps) | 1)
                    height = median_filter(nov, size=window, mode="nearest") + ADAPTIVE_DELTA
                peaks, _ = find_peaks(nov, height=height, distance=max(1, int(min_dist_sec * bps)))
                times = [float(beat_times[p]) for p in peaks if p < len(beat_times)]
        self._times[key] = times
        return times

    def gate_regions(self, gate: str) -> list[tuple[float, float]]:
        spec = GATES[gate]
        tag = f"{spec.frame_sec:g}"
        return gate_regions(self._gate[f"rms_{tag}"], self._gate[f"flat_{tag}"], self.sr, spec)

    def segment(self, cfg: SegConfig) -> list[tuple[float, float]]:
        min_sec = GATES[cfg.gate].min_sec
        times = [] if cfg.kernel == "off" else self.novelty_times(cfg)
        segments: list[tuple[float, float]] = []
        for start, end in self.gate_regions(cfg.gate):
            splits = sorted(t for t in times if start < t < end)
            for seg_start, seg_end in zip([start] + splits, splits + [end]):
                if (seg_end - seg_start) >= min_sec:
                    segments.append((seg_start, seg_end))
        return segments
