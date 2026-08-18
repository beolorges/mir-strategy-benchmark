"""Métrica frame-level para avaliação do pipeline end-to-end.

`run_pipeline_benchmark` combina qualquer segmentador × qualquer identificador
e mede a fração de frames 1-segundo que o pipeline rotulou corretamente vs. o
ground truth — a única métrica que avalia as duas etapas juntas numa só número.
Não está incluída no `bench-all` (métricas de segmentação e identificação são
mantidas separadas lá para facilitar diagnóstico).
"""

from __future__ import annotations

import math
from pathlib import Path

NO_MUSIC = "__silence__"
RESOLUTION_SEC = 1.0  # grade 1-segundo (mesma resolução do OSSL paper)


def frame_labels(
    segments: list[tuple[float, float, str]],
    resolution: float,
    limit: float,
) -> list[str]:
    """Grade de `resolution`s sobre [0, limit].

    Cada frame recebe o rótulo do segmento que cobre o centro do frame,
    ou NO_MUSIC se nenhum segmento o cobre.
    """
    if limit <= 0:
        return []
    n = math.ceil(limit / resolution)
    labels = [NO_MUSIC] * n
    for i in range(n):
        center = (i + 0.5) * resolution
        for start, end, label in segments:
            if start <= center < end:
                labels[i] = label
                break
    return labels


def frame_accuracy(gt_labels: list[str], pred_labels: list[str]) -> float:
    """Fração de frames onde pred_labels[i] == gt_labels[i]."""
    if not gt_labels:
        return 0.0
    correct = sum(1 for g, p in zip(gt_labels, pred_labels) if g == p)
    return round(correct / len(gt_labels), 4)


def run_pipeline_benchmark(
    dataset_root: str | Path,
    seg_method: str,
    id_method: str,
    limit: float = 1800.0,
    item_ids: list[str] | None = None,
    cache_path: str | Path | None = None,
    force: bool = False,
    force_items: list[str] | None = None,
    source_separation: str = "none",
    resolution: float = RESOLUTION_SEC,
) -> dict:
    """Combina seg_method + id_method e mede frame_accuracy vs. ground truth.

    Usa sempre as fronteiras do segmentador (não do ground truth), de modo que
    ambas as etapas — segmentação e identificação — contribuem para o erro.
    O resultado é o único número que mede o pipeline end-to-end.

    Cache incremental: um `results/bench_pipeline_{seg}_{id}.json` anterior é
    reaproveitado item a item. `force=True` recalcula tudo; `force_items` só
    os listados.
    """
    from mirbench.benchmark import load_cached_items
    from mirbench.benchmark.identification import identify_item
    from mirbench.benchmark.segmentation import segment_item
    from mirbench.dataset import load_dataset
    from mirbench.schemas import LabeledSegment

    items = load_dataset(dataset_root, item_ids=item_ids)
    if not items:
        raise ValueError(f"nenhum item encontrado em {dataset_root}")

    cached = {} if force else load_cached_items(cache_path)
    force_items_set = set(force_items or [])

    per_item: dict[str, dict] = {}
    for item in items:
        cached_entry = cached.get(item.item_id)
        if item.item_id not in force_items_set and cached_entry is not None:
            per_item[item.item_id] = cached_entry
            continue

        gt_result = item.ground_truth()
        last_gt_end = max((s.end_time for s in gt_result.segments), default=0.0)
        effective_limit = min(limit, last_gt_end) if last_gt_end > 0 else limit

        seg_result = segment_item(item, seg_method, limit=effective_limit)
        id_result  = identify_item(
            item, id_method,
            limit=effective_limit,
            source_separation=source_separation,
        )

        def _to_triples(segs: list[LabeledSegment]) -> list[tuple[float, float, str]]:
            return [
                (s.start_time, s.end_time, s.file)
                for s in segs
                if s.end_time > s.start_time
            ]

        gt_triples   = _to_triples(gt_result.segments)
        pred_triples = _to_triples(id_result.segments)

        gt_frames   = frame_labels(gt_triples,   resolution, effective_limit)
        pred_frames = frame_labels(pred_triples,  resolution, effective_limit)
        fa = frame_accuracy(gt_frames, pred_frames)

        per_item[item.item_id] = {
            "frame_accuracy": fa,
            "effective_limit_sec": round(effective_limit, 1),
            "gt_segments": len(gt_result.segments),
            "pred_segments": len(seg_result.segments),
        }

    n = len(per_item)
    mean_fa = (
        round(sum(v["frame_accuracy"] for v in per_item.values()) / n, 4)
        if n else None
    )

    return {
        "seg_method": seg_method,
        "id_method": id_method,
        "source_separation": source_separation,
        "items_evaluated": n,
        "mean_frame_accuracy": mean_fa,
        "items": per_item,
    }
