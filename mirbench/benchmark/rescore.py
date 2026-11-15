"""Repontuação a partir das predições já gravadas em `runs/`, sem reclassificar.

O ground truth só entra na hora de pontuar: segmentadores e identificadores nunca o veem (exceto as
fronteiras, na identificação). Quando o GT é revisado, as predições continuam valendo e só as notas precisam
ser refeitas. `mirbench rescore` faz isso para tudo o que tem detalhe gravado:

- `runs/bench_identification_<método>[_<sep>].json`: o rótulo de GT e `correct` de cada trecho, `segment_accuracy`
  por item e o resumo em `results/bench_identification_*.json`. Vale quando as fronteiras do GT não mudaram; se mudaram
  (ou o item ganhou/perdeu trechos), o detalhe é **obsoleto** e o item tem de ser reclassificado.
- `runs/<seg>_<id>.json` (detalhe do `bench-pipeline --runs-dir`): o GT majoritário e a pureza de cada trecho previsto e todos
  os `results/bench_pipeline_<seg>_<id>*.json` do par, mantendo a métrica e o `--min-confidence` de cada um. Vale quando o
  limite efetivo de áudio do item (fim do último trecho do GT, até 30 min) não mudou; senão os trechos previstos cobrem outra
  região e o item tem de ser rodado de novo.

Itens que saíram do dataset são descartados dos resultados. Nada é gravado se algum item estiver obsoleto.
"""

from __future__ import annotations

import json
from pathlib import Path

from mirbench.benchmark.identification import DEFAULT_LIMIT_SEC, _to_triples, compute_segment_accuracy
from mirbench.benchmark.pipeline import (
    METRIC_KEYS,
    RESOLUTION_SEC,
    effective_limit_for,
    score_item,
    segment_detail,
    summarize_pipeline,
)

BOUNDARY_TOL_SEC = 1e-3  # o detalhe de identificação guarda os tempos arredondados em 3 casas


class StaleDetailError(ValueError):
    """O detalhe gravado não corresponde mais ao GT (fronteiras ou limite de áudio diferentes)."""


def rescore_identification(
    detail_items: dict[str, dict],
    gt_by_item: dict[str, list],
    limit: float = DEFAULT_LIMIT_SEC,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """`(detalhe novo, registros de results/)` por item, com o GT atual. Itens fora de `gt_by_item` são descartados."""
    new_detail: dict[str, dict] = {}
    results: dict[str, dict] = {}
    stale: list[str] = []
    for item_id, entry in detail_items.items():
        if item_id not in gt_by_item:
            continue
        gt_segments = gt_by_item[item_id]
        gt_triples = _to_triples(gt_segments)
        segs = entry["segments"]
        effective_limit = round(effective_limit_for(gt_segments, limit), 1)
        aligned = len(segs) == len(gt_triples) and all(
            abs(s["start_time"] - g[0]) <= BOUNDARY_TOL_SEC and abs(s["end_time"] - g[1]) <= BOUNDARY_TOL_SEC
            for s, g in zip(segs, gt_triples)
        )
        if not aligned or effective_limit != entry["effective_limit_sec"]:
            stale.append(item_id)
            continue
        new_segs = [dict(s, gt=g[2], correct=g[2] == s["pred"]) for s, g in zip(segs, gt_triples)]
        accuracy = compute_segment_accuracy(gt_triples, [(s["start_time"], s["end_time"], s["pred"]) for s in new_segs])
        results[item_id] = {"segment_accuracy": accuracy, "effective_limit_sec": effective_limit}
        new_detail[item_id] = {**results[item_id], "segments": new_segs}
    if stale:
        raise StaleDetailError(
            "detalhe de identificação obsoleto (fronteiras do GT ou limite de áudio mudaram; reclassifique): " + ", ".join(sorted(stale))
        )
    return new_detail, results


def _pred_triples(entry: dict) -> list[tuple]:
    return [(s["start_time"], s["end_time"], s["pred"], s["confidence"]) for s in entry["segments"] if s["end_time"] > s["start_time"]]


def _gt_triples(gt_segments: list) -> list[tuple]:
    return [(s.start_time, s.end_time, s.file, s.confidence) for s in gt_segments if s.end_time > s.start_time]


def _check_pipeline_item(item_id: str, entry: dict, gt_segments: list, limit: float) -> float:
    effective_limit = effective_limit_for(gt_segments, limit)
    if round(effective_limit, 1) != entry["effective_limit_sec"]:
        raise StaleDetailError(
            f"detalhe de pipeline obsoleto (o limite de áudio do GT mudou de {entry['effective_limit_sec']} para "
            f"{round(effective_limit, 1)} s; rode de novo): {item_id}"
        )
    return effective_limit


def rescore_pipeline(
    detail_items: dict[str, dict],
    gt_by_item: dict[str, list],
    *,
    seg_method: str,
    id_method: str,
    source_separation: str = "none",
    metric: str = "frame",
    min_confidence: float | None = None,
    resolution: float = RESOLUTION_SEC,
    limit: float = DEFAULT_LIMIT_SEC,
) -> dict:
    """Resultado de `run_pipeline_benchmark` para `metric`, calculado do detalhe gravado e do GT atual."""
    if metric not in METRIC_KEYS:
        raise ValueError(f"metric inválido: {metric!r}")
    per_item: dict[str, dict] = {}
    stale: list[str] = []
    for item_id, entry in detail_items.items():
        if item_id not in gt_by_item:
            continue
        gt_segments = gt_by_item[item_id]
        try:
            effective_limit = _check_pipeline_item(item_id, entry, gt_segments, limit)
        except StaleDetailError:
            stale.append(item_id)
            continue
        score, extra = score_item(metric, _gt_triples(gt_segments), _pred_triples(entry), resolution, effective_limit, min_confidence)
        per_item[item_id] = {
            METRIC_KEYS[metric]: score,
            "effective_limit_sec": round(effective_limit, 1),
            "gt_segments": len(gt_segments),
            "pred_segments": len(entry["segments"]),
            **extra,
        }
    if stale:
        raise StaleDetailError("detalhe de pipeline obsoleto (o limite de áudio do GT mudou; rode de novo): " + ", ".join(sorted(stale)))
    return summarize_pipeline(seg_method, id_method, source_separation, metric, min_confidence, per_item)


def rescore_pipeline_detail(
    detail_items: dict[str, dict],
    gt_by_item: dict[str, list],
    limit: float = DEFAULT_LIMIT_SEC,
) -> dict[str, dict]:
    """Detalhe por trecho previsto com os campos de GT (`gt`, `correct`, `gt_purity`, `gt_labels`) refeitos."""
    out: dict[str, dict] = {}
    for item_id, entry in detail_items.items():
        if item_id not in gt_by_item:
            continue
        gt_segments = gt_by_item[item_id]
        _check_pipeline_item(item_id, entry, gt_segments, limit)
        gt_triples = _gt_triples(gt_segments)
        out[item_id] = {
            "effective_limit_sec": entry["effective_limit_sec"],
            "segments": [segment_detail(gt_triples, s["start_time"], s["end_time"], s["pred"], s["confidence"]) for s in entry["segments"]],
        }
    return out


def _write_json(path: Path, data: dict, trailing_newline: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + ("\n" if trailing_newline else ""), encoding="utf-8")


def rescore_all(
    dataset_items: dict[str, list],
    runs_dir: str | Path,
    results_dir: str | Path,
    limit: float = DEFAULT_LIMIT_SEC,
    source_separation: str | None = "none",
) -> list[Path]:
    """Repontua tudo o que tem detalhe em `runs_dir` e regrava `runs_dir` e `results_dir`. Devolve os arquivos gravados.

    `source_separation` filtra os arquivos de detalhe pela separação de fontes usada (`"none"` por padrão; `None` = todos).
    Arquivos de outra separação ficam intocados.

    Primeiro calcula tudo; se algum item estiver obsoleto levanta `StaleDetailError` sem gravar nada.
    """
    runs, results = Path(runs_dir), Path(results_dir)
    writes: list[tuple[Path, dict, bool]] = []

    for path in sorted(runs.glob("bench_identification_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if source_separation is not None and data.get("source_separation", "none") != source_separation:
            continue
        new_detail, items = rescore_identification(data["items"], dataset_items, limit)
        sep = data.get("source_separation", "none")
        writes.append((path, {**data, "items": new_detail}, False))
        n = len(items)
        mean = round(sum(v["segment_accuracy"] for v in items.values()) / n, 4) if n else None
        sep_suffix = f"_{sep}" if sep != "none" else ""
        writes.append((results / f"bench_identification_{data['method']}{sep_suffix}.json",
                       {"method": data["method"], "source_separation": sep, "items_evaluated": n, "mean_segment_accuracy": mean, "items": items}, True))

    existing = {}
    for rpath in sorted(results.glob("bench_pipeline_*.json")):
        try:
            rd = json.loads(rpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        existing.setdefault((rd.get("seg_method"), rd.get("id_method"), rd.get("source_separation", "none")), []).append((rpath, rd))

    for path in sorted(runs.glob("*.json")):
        if path.name.startswith("bench_identification_"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "seg_method" not in data or "items" not in data:
            continue
        seg, idm, sep = data["seg_method"], data["id_method"], data.get("source_separation", "none")
        if source_separation is not None and sep != source_separation:
            continue
        common = dict(seg_method=seg, id_method=idm, source_separation=sep, limit=limit)
        writes.append((path, {**data, "items": rescore_pipeline_detail(data["items"], dataset_items, limit)}, True))
        targets = existing.get((seg, idm, sep)) or [(results / f"bench_pipeline_{seg}_{idm}.json", {"metric": "frame"})]
        for rpath, rd in targets:
            metric = rd.get("metric", "frame")
            writes.append((rpath, rescore_pipeline(data["items"], dataset_items, metric=metric, min_confidence=rd.get("min_confidence"), **common), True))

    for path, data, newline in writes:
        _write_json(path, data, newline)
    return [w[0] for w in writes]
