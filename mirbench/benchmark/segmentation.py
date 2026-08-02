"""Benchmark de segmentação: boundary F-measure via mir_eval.

Compara os trechos previstos por um segmentador contra os trechos do ground
truth (derivados de `ground_truth.json`). Cada início/fim de trecho vira um
ponto de fronteira — uma troca para silêncio conta como fronteira tanto quanto
uma troca entre duas músicas.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Sequence

import mir_eval
import numpy as np

from mirbench.audio import SR, extract_audio, load_waveform
from mirbench.dataset import Item, load_dataset
from mirbench.schemas import Segment, SegmentationResult
from mirbench.segmentation import SEGMENTERS

DEFAULT_WINDOWS: tuple[float, ...] = (0.5, 3.0)


def _to_intervals(segments: Sequence[Segment]) -> np.ndarray:
    if not segments:
        return np.zeros((0, 2))
    return np.array([[s.start_time, s.end_time] for s in segments], dtype=float)


def boundary_scores(
    gt_segments: Sequence[Segment],
    pred_segments: Sequence[Segment],
    windows: tuple[float, ...] = DEFAULT_WINDOWS,
) -> dict[str, dict[str, float]]:
    """Precisão/recall/F1 de fronteiras, para cada janela de tolerância."""
    ref = _to_intervals(gt_segments)
    est = _to_intervals(pred_segments)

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


def segment_item(item: Item, method: str) -> SegmentationResult:
    """Roda o segmentador `method` sobre o vídeo do item."""
    wav_path = extract_audio(item.video_path)
    y = load_waveform(wav_path, sr=SR)
    raw_segments = SEGMENTERS[method](y, SR)
    return SegmentationResult(
        item_id=item.item_id,
        video_file=item.video_path.name,
        method=method,
        segments=[Segment(start_time=s, end_time=e) for s, e in raw_segments],
    )


def run_segmentation_benchmark(
    dataset_root: str | Path,
    method: str,
    windows: tuple[float, ...] = DEFAULT_WINDOWS,
    item_ids: list[str] | None = None,
) -> dict:
    """Roda `method` em todo item do dataset e mede boundary F1 vs ground truth."""
    items = load_dataset(dataset_root, item_ids=item_ids)
    if not items:
        raise ValueError(f"nenhum item encontrado em {dataset_root}")

    per_item: dict[str, dict] = {}
    for item in items:
        gt = item.ground_truth()
        pred = segment_item(item, method)
        per_item[item.item_id] = {
            "windows": boundary_scores(gt.segments, pred.segments, windows),
            "gt_segments": len(gt.segments),
            "pred_segments": len(pred.segments),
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


def save_benchmark(results: dict, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
