"""Benchmark de segmentação: boundary F-measure via mir_eval.

Compara os trechos previstos por um segmentador contra os trechos do ground
truth (derivados de `ground_truth.json`). Cada início/fim de trecho vira um
ponto de fronteira — uma troca para silêncio conta como fronteira tanto quanto
uma troca entre duas músicas.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Sequence

import mir_eval
import numpy as np

from mirbench.audio import SR, extract_audio, load_waveform
from mirbench.benchmark import load_cached_items
from mirbench.dataset import Item, load_dataset
from mirbench.schemas import Segment, SegmentationResult
from mirbench.segmentation import SEGMENTERS

DEFAULT_WINDOWS: tuple[float, ...] = (0.5, 3.0)
DEFAULT_LIMIT_SEC = 1800.0


def _to_intervals(segments: Sequence[Segment], limit: float | None = None) -> np.ndarray:
    if not segments:
        return np.zeros((0, 2))
    rows: list[list[float]] = []
    for s in segments:
        start, end = s.start_time, s.end_time
        if limit is not None:
            start, end = max(0.0, min(start, limit)), max(0.0, min(end, limit))
        if end > start:
            rows.append([start, end])
    return np.array(rows, dtype=float) if rows else np.zeros((0, 2))


def boundary_scores(
    gt_segments: Sequence[Segment],
    pred_segments: Sequence[Segment],
    windows: tuple[float, ...] = DEFAULT_WINDOWS,
    limit: float | None = None,
) -> dict[str, dict[str, float]]:
    """Precisão/recall/F1 de fronteiras, para cada janela de tolerância.

    `limit`, se dado, recorta os trechos de ambos os lados a [0, limit] antes
    de comparar — usado para alinhar um vídeo cujo áudio foi truncado com um
    ground truth que termina antes do fim real do vídeo.
    """
    ref = _to_intervals(gt_segments, limit)
    est = _to_intervals(pred_segments, limit)

    scores: dict[str, dict[str, float]] = {}
    for window in windows:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            precision, recall, f1 = mir_eval.segment.detection(ref, est, window=window)
        scores[f"{window}s"] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
        }
    return scores


def segment_item(item: Item, method: str, limit: float | None = None) -> SegmentationResult:
    """Roda o segmentador `method` sobre o vídeo do item.

    `limit`, se dado, trunca o áudio carregado a esse tanto de segundos —
    necessário para vídeos de horas de duração cujo ground truth só cobre os
    primeiros ~30 minutos (senão a separação harmônica do self_similarity
    tenta processar o vídeo inteiro).
    """
    wav_path = extract_audio(item.video_path)
    y = load_waveform(wav_path, sr=SR, duration=limit)
    raw_segments = SEGMENTERS[method](y, SR)
    return SegmentationResult(
        item_id=item.item_id,
        video_file=item.video_path.name,
        method=method,
        segments=[Segment(start_time=s, end_time=e) for s, e in raw_segments],
    )


def _cache_hit(cached_entry: dict | None, windows: tuple[float, ...]) -> bool:
    """Um item do cache só serve se já tem todas as janelas pedidas agora."""
    if cached_entry is None:
        return False
    cached_windows = cached_entry.get("windows", {})
    return all(f"{w}s" in cached_windows for w in windows)


def run_segmentation_benchmark(
    dataset_root: str | Path,
    method: str,
    windows: tuple[float, ...] = DEFAULT_WINDOWS,
    item_ids: list[str] | None = None,
    limit: float = DEFAULT_LIMIT_SEC,
    cache_path: str | Path | None = None,
    force: bool = False,
    force_items: list[str] | None = None,
) -> dict:
    """Roda `method` em todo item do dataset e mede boundary F1 vs ground truth.

    Se `cache_path` aponta pra um `results/bench_segmentation_*.json` de uma
    rodada anterior, itens já presentes lá (com as mesmas `windows`) são
    reaproveitados em vez de recalculados — rodar de novo com o mesmo
    `cache_path` só processa itens novos. `force=True` ignora o cache
    inteiro; `force_items` recalcula só os item_ids listados.
    """
    items = load_dataset(dataset_root, item_ids=item_ids)
    if not items:
        raise ValueError(f"nenhum item encontrado em {dataset_root}")

    cached = {} if force else load_cached_items(cache_path)
    force_items_set = set(force_items or [])

    per_item: dict[str, dict] = {}
    for item in items:
        cached_entry = cached.get(item.item_id)
        if item.item_id not in force_items_set and _cache_hit(cached_entry, windows):
            per_item[item.item_id] = cached_entry
            continue

        gt = item.ground_truth()
        last_gt_end = max((s.end_time for s in gt.segments), default=0.0)
        effective_limit = min(limit, last_gt_end) if last_gt_end > 0 else limit
        pred = segment_item(item, method, limit=effective_limit)
        per_item[item.item_id] = {
            "windows": boundary_scores(gt.segments, pred.segments, windows, limit=effective_limit),
            "gt_segments": len(gt.segments),
            "pred_segments": len(pred.segments),
            "effective_limit_sec": round(effective_limit, 1),
        }

    mean: dict[str, dict[str, float]] = {}
    for window in windows:
        key = f"{window}s"
        mean[key] = {
            metric: round(
                sum(v["windows"][key][metric] for v in per_item.values()) / len(per_item),
                4,
            )
            for metric in ("precision", "recall", "f1")
        }

    return {
        "method": method,
        "items_evaluated": len(per_item),
        "mean": mean,
        "items": per_item,
    }
