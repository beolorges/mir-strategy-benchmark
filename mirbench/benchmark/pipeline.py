"""Métricas de avaliação do pipeline end-to-end (segmentação + identificação).

`run_pipeline_benchmark` combina qualquer segmentador × qualquer identificador
e mede o quanto o pipeline acerta vs. o ground truth — a única função que
avalia as duas etapas juntas. Duas métricas disponíveis via `metric=`:

- `"frame"` (default): `frame_accuracy` — fração de frames de 1s (grade fixa)
  cujo rótulo bate com o do ground truth no ponto central do frame.
- `"majority"`: `majority_vote_accuracy` — fração de trechos *previstos* (pelo
  segmentador) cujo rótulo bate com o rótulo do ground truth que mais tempo
  ocupa dentro daquele trecho (soma de sobreposição, não ponto central).

Não está incluída no `bench-all` (métricas de segmentação e identificação são
mantidas separadas lá para facilitar diagnóstico).
"""

from __future__ import annotations

import math
from pathlib import Path

NO_MUSIC = "__silence__"
RESOLUTION_SEC = 1.0  # grade 1-segundo (mesma resolução do OSSL paper)
GROUND_TRUTH_SEG = "ground_truth"  # pseudo-segmentador: usa as fronteiras do GT (teto do pipeline)


def frame_labels(
    segments: list[tuple],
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
        for start, end, label, *_ in segments:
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


def majority_gt_label(
    gt_triples: list[tuple],
    start: float,
    end: float,
) -> str:
    """Rótulo de GT com mais tempo de sobreposição em [start, end).

    Soma a duração de sobreposição de cada trecho de GT que intersecta a
    janela, por rótulo (fragmentos do mesmo rótulo dentro da janela somam), e
    devolve o rótulo de maior soma. Sem nenhuma sobreposição, devolve
    `NO_MUSIC`. Em empate, devolve o rótulo cujo primeiro fragmento aparece
    mais cedo em `gt_triples`.
    """
    overlap: dict[str, float] = {}
    for gs, ge, label, *_ in gt_triples:
        ov = min(end, ge) - max(start, gs)
        if ov > 0:
            overlap[label] = overlap.get(label, 0.0) + ov
    if not overlap:
        return NO_MUSIC
    return max(overlap, key=overlap.get)

UNKNOWN_LABEL = "unknown"
MIN_CONFIDENCE = 0.01


def majority_vote_accuracy(
    gt_triples: list[tuple],
    pred_triples: list[tuple],
) -> float:
    """Fração de `pred_triples` cujo rótulo bate com `majority_gt_label` do
    próprio intervalo previsto. Conta por trecho, não por tempo.

    Cada tripla é `(start, end, rótulo[, confidence])`. Trechos previstos como
    `unknown`, ou com `confidence < MIN_CONFIDENCE`, são descartados do
    numerador e do denominador. `confidence` ausente/`None` (métodos sem medida de
    confiança) não descarta o trecho. Se todos forem descartados, devolve 0.0."""
    correct = 0
    considered = 0
    for start, end, pred_label, *rest in pred_triples:
        confidence = rest[0] if rest else None
        if pred_label == UNKNOWN_LABEL or (confidence is not None and confidence < MIN_CONFIDENCE):
            continue
        considered += 1
        if majority_gt_label(gt_triples, start, end) == pred_label:
            correct += 1
    if considered == 0:
        return 0.0
    return round(correct / considered, 4)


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
    metric: str = "frame",
) -> dict:
    """Combina seg_method + id_method e mede o pipeline vs. ground truth.

    O identificador roda sobre as fronteiras produzidas por `seg_method`, de
    modo que ambas as etapas — segmentação e identificação — contribuem para o
    erro. É a única função que mede o pipeline end-to-end.

    `metric="frame"` (default) mede `frame_accuracy` (grade de `resolution`s,
    ponto central). `metric="majority"` mede `majority_vote_accuracy`: por
    trecho previsto, acerta se o rótulo bate com o do ground truth que mais
    tempo ocupa dentro daquele trecho — ver `majority_gt_label`.

    `seg_method="ground_truth"` usa as fronteiras do próprio ground truth como
    entrada da identificação (nenhum segmentador roda) — dá o teto do pipeline
    para um `id_method`: o quanto a identificação erra quando a segmentação é
    perfeita, na mesma métrica do pipeline real.

    Cache incremental: um `results/bench_pipeline_{seg}_{id}.json` anterior é
    reaproveitado item a item. `force=True` recalcula tudo; `force_items` só
    os listados. O cache é ciente da métrica: um item cujo registro não tem a
    chave da métrica pedida é recalculado (evita reaproveitar `frame_accuracy`
    quando se pede `majority`, ou vice-versa).
    """
    if metric not in ("frame", "majority"):
        raise ValueError(f"metric inválido: {metric!r} (use 'frame' ou 'majority')")
    metric_key = "frame_accuracy" if metric == "frame" else "majority_vote_accuracy"

    from mirbench.benchmark import load_cached_items
    from mirbench.benchmark.identification import identify_item
    from mirbench.benchmark.segmentation import segment_item
    from mirbench.dataset import load_dataset
    from mirbench.schemas import LabeledSegment, Segment, SegmentationResult

    items = load_dataset(dataset_root, item_ids=item_ids)
    if not items:
        raise ValueError(f"nenhum item encontrado em {dataset_root}")

    cached = {} if force else load_cached_items(cache_path)
    force_items_set = set(force_items or [])

    per_item: dict[str, dict] = {}
    for item in items:
        cached_entry = cached.get(item.item_id)
        if (
            item.item_id not in force_items_set
            and cached_entry is not None
            and metric_key in cached_entry
        ):
            per_item[item.item_id] = cached_entry
            continue

        gt_result = item.ground_truth()
        last_gt_end = max((s.end_time for s in gt_result.segments), default=0.0)
        effective_limit = min(limit, last_gt_end) if last_gt_end > 0 else limit

        if seg_method == GROUND_TRUTH_SEG:
            seg_result = SegmentationResult(
                item_id=gt_result.item_id,
                video_file=gt_result.video_file,
                method=GROUND_TRUTH_SEG,
                segments=[
                    Segment(start_time=s.start_time, end_time=s.end_time)
                    for s in gt_result.segments
                ],
            )
        else:
            seg_result = segment_item(item, seg_method, limit=effective_limit)

        id_result = identify_item(
            item, id_method,
            limit=effective_limit,
            source_separation=source_separation,
            segmentation=seg_result,
        )

        def _to_triples(segs: list[LabeledSegment]) -> list[tuple[float, float, str, float]]:
            return [
                (s.start_time, s.end_time, s.file, s.confidence)
                for s in segs
                if s.end_time > s.start_time
            ]

        gt_triples   = _to_triples(gt_result.segments)
        pred_triples = _to_triples(id_result.segments)

        if metric == "majority":
            score = majority_vote_accuracy(gt_triples, pred_triples)
        else:
            gt_frames   = frame_labels(gt_triples,   resolution, effective_limit)
            pred_frames = frame_labels(pred_triples,  resolution, effective_limit)
            score = frame_accuracy(gt_frames, pred_frames)

        per_item[item.item_id] = {
            metric_key: score,
            "effective_limit_sec": round(effective_limit, 1),
            "gt_segments": len(gt_result.segments),
            "pred_segments": len(seg_result.segments),
        }

    n = len(per_item)
    mean_score = (
        round(sum(v[metric_key] for v in per_item.values()) / n, 4)
        if n else None
    )

    return {
        "seg_method": seg_method,
        "id_method": id_method,
        "source_separation": source_separation,
        "metric": metric,
        "items_evaluated": n,
        f"mean_{metric_key}": mean_score,
        "items": per_item,
    }
