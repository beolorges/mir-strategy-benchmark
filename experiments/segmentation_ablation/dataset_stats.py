"""Estatísticas do dataset anotado citadas no texto do paper: tamanho, duração dos trechos e tempo sem música anotada.

O GT só tem música; o tempo que nenhum trecho do GT cobre (silêncio, efeito, diálogo ou música não anotada) é o "tempo sem música
anotada". Tudo é medido até o limite de áudio de cada item (o menor entre 1.800 s e o fim do último trecho do GT, o mesmo do pipeline).

    python -m experiments.segmentation_ablation.dataset_stats --dataset D [--out results/dataset_stats.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from mirbench.benchmark.pipeline import effective_limit_for
from mirbench.dataset import load_dataset

RESULTS = Path(__file__).resolve().parent / "results"
LIMIT_SEC = 1800.0


def covered_seconds(intervals: list[tuple[float, float]], limit: float) -> float:
    """Tempo (s) coberto pela união dos intervalos, cortada em [0, limit]."""
    total, end = 0.0, 0.0
    for start, stop in sorted((max(0.0, s), min(limit, e)) for s, e in intervals if e > s):
        if stop <= end:
            continue
        total += stop - max(start, end)
        end = stop
    return total


def item_stats(segments: list[tuple[float, float, str]], limit_sec: float = LIMIT_SEC) -> dict:
    """Contagem, durações e tempo sem música anotada de um item, a partir dos trechos do GT `(início, fim, faixa)`."""
    limit = effective_limit_for([type("S", (), {"end_time": e}) for _, e, _ in segments], limit_sec)
    music = covered_seconds([(s, e) for s, e, _ in segments], limit)
    return {
        "n_segments": len(segments),
        "durations": [e - s for s, e, _ in segments],
        "limit_sec": limit,
        "music_sec": music,
        "unannotated_share": (limit - music) / limit if limit > 0 else 0.0,
        "n_tracks": len({f for _, _, f in segments}),
    }


def summarize(per_item: dict[str, dict]) -> dict:
    durations = np.concatenate([np.asarray(v["durations"], dtype=float) for v in per_item.values()])
    limits = np.array([v["limit_sec"] for v in per_item.values()])
    return {
        "n_items": len(per_item),
        "n_segments": int(sum(v["n_segments"] for v in per_item.values())),
        "segments_per_item": float(np.mean([v["n_segments"] for v in per_item.values()])),
        "segment_sec_min": float(durations.min()), "segment_sec_median": float(np.median(durations)), "segment_sec_max": float(durations.max()),
        "hours_evaluated": float(limits.sum() / 3600.0),
        "unannotated_share_mean": float(np.mean([v["unannotated_share"] for v in per_item.values()])),
        "unannotated_share_pooled": float(1.0 - sum(v["music_sec"] for v in per_item.values()) / limits.sum()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dataset_stats")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", default=str(RESULTS / "dataset_stats.json"))
    args = parser.parse_args(argv)
    per_item = {}
    for item in load_dataset(args.dataset):
        segs = [(s.start_time, s.end_time, s.file) for s in item.ground_truth().segments if s.end_time > s.start_time]
        per_item[item.item_id] = item_stats(segs)
    summary = summarize(per_item)
    Path(args.out).write_text(json.dumps({"summary": summary, "items": per_item}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
