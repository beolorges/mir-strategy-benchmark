"""Métrica frame-level para avaliação do pipeline end-to-end."""

import math

NO_MUSIC = "__silence__"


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
