"""Benchmark de identificação: music_accuracy e full_accuracy vs ground truth.

Métricas portadas de `tcc/chords/chords/evaluate/benchmark.py:85-132`. Rodam
sempre sobre as fronteiras do *ground truth* (segmentação oráculo) — nunca
sobre a saída de um segmentador — para isolar a qualidade da identificação do
erro de segmentação.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from mirbench.audio import SR, extract_audio, load_waveform
from mirbench.dataset import Item, load_dataset
from mirbench.identification import IDENTIFIERS
from mirbench.schemas import IdentificationResult, LabeledSegment, Segment, SegmentationResult, label_segments

DEFAULT_LIMIT_SEC = 1800.0

Segment3 = tuple[float, float, str]


def _to_triples(segments: Sequence[LabeledSegment]) -> list[Segment3]:
    return [(s.start_time, s.end_time, s.file) for s in segments if s.end_time > s.start_time]


def _clip(segs: list[Segment3], limit: float) -> list[Segment3]:
    clipped: list[Segment3] = []
    for s, e, label in segs:
        s = max(s, 0.0)
        e = min(e, limit)
        if e > s:
            clipped.append((s, e, label))
    return clipped


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _covered_time(segs: list[Segment3], limit: float) -> float:
    """Tempo total coberto por qualquer trecho (união), recortado a [0, limit]."""
    events: list[tuple[float, int]] = []
    for s, e, _ in _clip(segs, limit):
        events.append((s, 1))
        events.append((e, -1))
    events.sort()
    total = 0.0
    depth = 0
    prev = 0.0
    for t, delta in events:
        if depth > 0:
            total += t - prev
        depth += delta
        prev = t
    return total


def compute_accuracies(
    gt: list[Segment3],
    pred: list[Segment3],
    limit: float,
) -> tuple[float, float]:
    """
    Devolve (music_accuracy, full_accuracy).

    music_accuracy: tempo correto / tempo total de música no ground truth.
    full_accuracy: (tempo correto de música + silêncio corretamente
    identificado) / limite. Silêncio correto é o tempo em que nem o GT nem a
    previsão têm rótulo.
    """
    gt = _clip(gt, limit)
    pred = _clip(pred, limit)

    total_gt_music = sum(e - s for s, e, _ in gt)
    correct_music = 0.0
    for gs, ge, glabel in gt:
        for ps, pe, plabel in pred:
            if plabel == glabel:
                correct_music += _overlap(gs, ge, ps, pe)
    music_acc = (correct_music / total_gt_music) if total_gt_music > 0 else 0.0

    gt_covered = _covered_time(gt, limit)
    pred_covered = _covered_time(pred, limit)
    both_covered = 0.0
    for gs, ge, _ in gt:
        for ps, pe, _ in pred:
            both_covered += _overlap(gs, ge, ps, pe)
    union_covered = gt_covered + pred_covered - both_covered
    correct_silence = limit - union_covered

    full_acc = (correct_music + correct_silence) / limit if limit > 0 else 0.0

    return round(music_acc, 4), round(full_acc, 4)


def identify_item(item: Item, method: str, limit: float | None = None) -> IdentificationResult:
    """Roda `method` sobre as fronteiras do ground truth do item (segmentação oráculo).

    `limit`, se dado, trunca o áudio carregado a esse tanto de segundos — os
    vídeos deste dataset variam de ~15 min a mais de 4h, mas o ground truth
    nunca passa de ~30 min, então carregar o vídeo inteiro é desperdício (e,
    para os mais longos, caro).
    """
    gt = item.ground_truth()
    seg_result = SegmentationResult(
        item_id=gt.item_id,
        video_file=gt.video_file,
        method="ground_truth",
        segments=[Segment(start_time=s.start_time, end_time=s.end_time) for s in gt.segments],
    )

    wav_path = extract_audio(item.video_path)
    y = load_waveform(wav_path, sr=SR, duration=limit)
    times = [(s.start_time, s.end_time) for s in gt.segments]

    identifier = IDENTIFIERS[method]
    predictions = identifier(y, SR, times, item.references_dir)

    return label_segments(seg_result, predictions, method=method)


def run_identification_benchmark(
    dataset_root: str | Path,
    method: str,
    limit: float = DEFAULT_LIMIT_SEC,
    item_ids: list[str] | None = None,
) -> dict:
    """Roda `method` sobre o ground truth de todo item e mede music/full accuracy."""
    items = load_dataset(dataset_root, item_ids=item_ids)
    if not items:
        raise ValueError(f"nenhum item encontrado em {dataset_root}")

    per_item: dict[str, dict] = {}
    for item in items:
        gt_triples = _to_triples(item.ground_truth().segments)
        last_gt_end = max((e for _, e, _ in gt_triples), default=0.0)
        effective_limit = min(limit, last_gt_end) if last_gt_end > 0 else limit

        pred_triples = _to_triples(identify_item(item, method, limit=effective_limit).segments)
        music_acc, full_acc = compute_accuracies(gt_triples, pred_triples, effective_limit)

        per_item[item.item_id] = {
            "music_accuracy": music_acc,
            "full_accuracy": full_acc,
            "effective_limit_sec": round(effective_limit, 1),
        }

    n = len(per_item)
    mean_music = round(sum(v["music_accuracy"] for v in per_item.values()) / n, 4) if n else None
    mean_full = round(sum(v["full_accuracy"] for v in per_item.values()) / n, 4) if n else None

    return {
        "method": method,
        "items_evaluated": n,
        "mean_music_accuracy": mean_music,
        "mean_full_accuracy": mean_full,
        "items": per_item,
    }
