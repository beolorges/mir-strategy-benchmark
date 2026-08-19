"""Benchmark de identificação: segment_accuracy vs ground truth.

Roda sempre sobre as fronteiras do *ground truth* (segmentação oráculo) —
nunca sobre a saída de um segmentador — para isolar a qualidade da
identificação do erro de segmentação. Como a segmentação usada é sempre a
correta (as fronteiras vêm do próprio GT), a única pergunta que faz sentido
responder é: para cada trecho, o rótulo previsto bate com o do ground truth?
`segment_accuracy` é exatamente essa fração, por contagem de trechos.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from mirbench.audio import SR, extract_audio, load_waveform
from mirbench.benchmark import load_cached_items
from mirbench.dataset import Item, load_dataset
from mirbench.identification import IDENTIFIERS
from mirbench.schemas import IdentificationResult, LabeledSegment, Segment, SegmentationResult, label_segments

DEFAULT_LIMIT_SEC = 1800.0

Segment3 = tuple[float, float, str]


def _to_triples(segments: Sequence[LabeledSegment]) -> list[Segment3]:
    return [(s.start_time, s.end_time, s.file) for s in segments if s.end_time > s.start_time]


def compute_segment_accuracy(gt: list[Segment3], pred: list[Segment3]) -> float:
    """
    Fração de trechos (por contagem, não por tempo) cujo rótulo previsto bate
    exatamente com o do ground truth. `pred[i]` é comparado a `gt[i]`
    diretamente — válido porque a identificação roda sobre as próprias
    fronteiras do ground truth, então os dois sempre têm a mesma contagem e
    ordem.
    """
    if not gt:
        return 0.0
    correct = sum(1 for (_, _, gl), (_, _, pl) in zip(gt, pred) if gl == pl)
    return round(correct / len(gt), 4)


def identify_item(
    item: Item,
    method: str,
    limit: float | None = None,
    source_separation: str = "none",
) -> IdentificationResult:
    """Roda `method` sobre as fronteiras do ground truth do item (segmentação oráculo).

    `source_separation="cinematic"` aplica o separador BandIt Plus ao áudio de
    consulta antes de chamar o identificador. As referências não são separadas
    (já são trilhas limpas). Requer o extra `ossl` + `MIRBENCH_MSS_DIR`.
    """
    gt = item.ground_truth()
    seg_result = SegmentationResult(
        item_id=gt.item_id,
        video_file=gt.video_file,
        method="ground_truth",
        segments=[Segment(start_time=s.start_time, end_time=s.end_time) for s in gt.segments],
    )

    wav_path = extract_audio(item.video_path)

    if source_separation == "cinematic":
        from mirbench.preprocessing.source_separation import separate_music_stem, stem_path
        precomputed = stem_path(item.video_path.parent, source_separation)
        if precomputed.exists():
            y = load_waveform(precomputed, sr=SR, duration=limit)
        else:
            y = load_waveform(wav_path, sr=SR, duration=limit)
            y = separate_music_stem(y, SR)
    else:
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
    cache_path: str | Path | None = None,
    force: bool = False,
    force_items: list[str] | None = None,
    source_separation: str = "none",
) -> dict:
    """Roda `method` sobre o ground truth de todo item e mede segment_accuracy.

    Se `cache_path` aponta pra um `results/bench_identification_*.json` de uma
    rodada anterior, itens já presentes lá são reaproveitados em vez de
    recalculados — rodar de novo com o mesmo `cache_path` só processa itens
    novos. `force=True` ignora o cache inteiro; `force_items` recalcula só os
    item_ids listados.
    """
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

        gt_triples = _to_triples(item.ground_truth().segments)
        last_gt_end = max((e for _, e, _ in gt_triples), default=0.0)
        effective_limit = min(limit, last_gt_end) if last_gt_end > 0 else limit

        pred_triples = _to_triples(
            identify_item(item, method, limit=effective_limit,
                          source_separation=source_separation).segments
        )
        segment_acc = compute_segment_accuracy(gt_triples, pred_triples)

        per_item[item.item_id] = {
            "segment_accuracy": segment_acc,
            "effective_limit_sec": round(effective_limit, 1),
        }

    n = len(per_item)
    mean_segment = round(sum(v["segment_accuracy"] for v in per_item.values()) / n, 4) if n else None

    return {
        "method": method,
        "source_separation": source_separation,
        "items_evaluated": n,
        "mean_segment_accuracy": mean_segment,
        "items": per_item,
    }
