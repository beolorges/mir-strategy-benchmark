"""Métricas de avaliação do pipeline end-to-end (segmentação + identificação).

`run_pipeline_benchmark` combina qualquer segmentador × qualquer identificador
e mede o quanto o pipeline acerta vs. o ground truth — a única função que
avalia as duas etapas juntas. Duas métricas disponíveis via `metric=`:

- `"frame"` (default): `frame_accuracy` — fração de frames de 1s (grade fixa)
  cujo rótulo bate com o do ground truth no ponto central do frame.
- `"majority"`: `majority_vote_accuracy` — fração de trechos *previstos* (pelo
  segmentador) cujo rótulo bate com o rótulo do ground truth que mais tempo
  ocupa dentro daquele trecho (soma de sobreposição, não ponto central).
- `"selective"`: `selective_accuracy` na mesma grade de 1s, mas só sobre os frames
  cobertos por trechos que passaram pelo filtro `min_confidence` (abstenção: o trecho
  é descartado inteiro, sem merge nem alteração de fronteira). Vem com `loss_rate`
  (tempo descartado) e `mean_confidence` — ver `selective_stats`.

Não está incluída no `bench-all` (métricas de segmentação e identificação são
mantidas separadas lá para facilitar diagnóstico).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from mirbench.silence import SILENCE_FILE

# Tempo que nenhum trecho previsto cobre recebe o rótulo de silêncio — o mesmo `file` dos segmentos de silêncio do GT
# (ver `mirbench.silence`), então o silêncio não coberto e o silêncio respondido pelo identificador contam igual.
NO_MUSIC = SILENCE_FILE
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


def _gt_overlaps(gt_triples: list[tuple], start: float, end: float) -> dict[str, float]:
    """Soma de sobreposição (s) de cada rótulo de GT com [start, end), na ordem do 1º fragmento."""
    overlap: dict[str, float] = {}
    for gs, ge, label, *_ in gt_triples:
        ov = min(end, ge) - max(start, gs)
        if ov > 0:
            overlap[label] = overlap.get(label, 0.0) + ov
    return overlap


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
    overlap = _gt_overlaps(gt_triples, start, end)
    if not overlap:
        return NO_MUSIC
    return max(overlap, key=overlap.get)


def segment_detail(
    gt_triples: list[tuple],
    start: float,
    end: float,
    pred: str,
    confidence: float | None,
) -> dict:
    """Registro de um trecho previsto, para análise de erros (`--runs-dir`).

    Os tempos, o rótulo e a confidence saem exatamente como vieram do
    segmentador/identificador (sem arredondar). `gt` é o rótulo de GT majoritário
    (`majority_gt_label`); `gt_purity` é a fração da duração do trecho ocupada
    por esse rótulo (tempo sem GT conta como impuro; 0 se não há GT no intervalo
    ou o trecho tem duração nula); `gt_labels` é o nº de rótulos de GT distintos
    com sobreposição > 0.
    """
    overlap = _gt_overlaps(gt_triples, start, end)
    gt_label = max(overlap, key=overlap.get) if overlap else NO_MUSIC
    duration = end - start
    purity = round(overlap[gt_label] / duration, 4) if overlap and duration > 0 else 0.0
    return {
        "start_time": start,
        "end_time": end,
        "pred": pred,
        "confidence": confidence,
        "gt": gt_label,
        "correct": pred == gt_label,
        "gt_purity": purity,
        "gt_labels": len(overlap),
    }


UNKNOWN_LABEL = "unknown"
METRIC_KEYS = {"frame": "frame_accuracy", "majority": "majority_vote_accuracy", "selective": "selective_accuracy"}


def majority_vote_stats(
    gt_triples: list[tuple],
    pred_triples: list[tuple],
    min_confidence: float | None = None,
) -> tuple[float, float]:
    """`(accuracy, coverage)` do majority-vote sobre os trechos previstos.

    Cada tripla é `(start, end, rótulo[, confidence])`. Um trecho previsto é
    correto se o rótulo bate com `majority_gt_label` do próprio intervalo.

    Por padrão (`min_confidence=None`) todo trecho previsto conta — `unknown`
    nunca bate com um rótulo de GT, logo conta como erro — e `coverage` é 1.0.

    Com `min_confidence`, o método pode **se abster**: trechos `unknown` ou com
    `confidence < min_confidence` saem do numerador e do denominador, e `coverage`
    (respondidos / previstos) deixa a abstenção visível. Sem esse número, a
    acurácia sozinha premia quem responde pouco. `confidence=None` (método sem
    medida de confiança) nunca é abstenção. A escala de `confidence` varia por
    método, então o limiar só é comparável dentro de um mesmo identificador.
    """
    if not pred_triples:
        return 0.0, 0.0
    answered = 0
    correct = 0
    for start, end, pred_label, *rest in pred_triples:
        if min_confidence is not None:
            confidence = rest[0] if rest else None
            if pred_label == UNKNOWN_LABEL or (confidence is not None and confidence < min_confidence):
                continue
        answered += 1
        if majority_gt_label(gt_triples, start, end) == pred_label:
            correct += 1
    coverage = round(answered / len(pred_triples), 4)
    if answered == 0:
        return 0.0, coverage
    return round(correct / answered, 4), coverage


def majority_vote_accuracy(
    gt_triples: list[tuple],
    pred_triples: list[tuple],
    min_confidence: float | None = None,
) -> float:
    """Só a acurácia de `majority_vote_stats` (ver lá o significado de `min_confidence`)."""
    return majority_vote_stats(gt_triples, pred_triples, min_confidence)[0]


def selective_stats(
    gt_triples: list[tuple],
    pred_triples: list[tuple],
    resolution: float,
    limit: float,
    min_confidence: float | None = None,
) -> dict:
    """Métrica seletiva: o pipeline responde só onde confia e reporta o que respondeu.

    Cada tripla é `(start, end, rótulo[, confidence])`. Com `min_confidence`, trechos
    `unknown` ou com `confidence < min_confidence` são **descartados** (abstenção, os
    tempos dos demais não mudam: não há merge nem reordenação); `confidence=None` nunca
    descarta. Sem limiar nada é descartado.

    Na mesma grade de `frame_accuracy` (ponto central de cada frame de `resolution`s),
    o espaço amostral de `selective_accuracy` e `mean_confidence` são só os frames
    cobertos por um trecho mantido:

    - `selective_accuracy`: fração desses frames cujo rótulo bate com o do GT (um frame
      com rótulo de faixa onde o GT não tem música é erro); `None` se nada foi mantido.
    - `loss_rate`: fração dos frames do item que ficaram sem resposta (1 - mantidos/total).
    - `mean_confidence`: confidence média desses frames (`None` sem nenhuma medida).

    Também devolve `frame_accuracy` do pipeline com o filtro (frame descartado = sem
    música, como num gap), `music_coverage` (fração dos frames de música do GT que
    seguem cobertos) e as contagens brutas, para agregar por tempo entre itens.
    """
    gt_frames = frame_labels(gt_triples, resolution, limit)
    n = len(gt_frames)
    kept = [
        t for t in pred_triples
        if min_confidence is None
        or not (t[2] == UNKNOWN_LABEL or (len(t) > 3 and t[3] is not None and t[3] < min_confidence))
    ]
    pred_frames = frame_labels(kept, resolution, limit)
    conf_sum, conf_frames = 0.0, 0
    for i in range(n):
        if pred_frames[i] == NO_MUSIC:
            continue
        center = (i + 0.5) * resolution
        for start, end, _label, *rest in kept:
            if start <= center < end:
                if rest and rest[0] is not None:
                    conf_sum += rest[0]
                    conf_frames += 1
                break
    retained = [p != NO_MUSIC for p in pred_frames]
    music = [g != NO_MUSIC for g in gt_frames]
    retained_frames = sum(retained)
    retained_hits = sum(1 for r, p, g in zip(retained, pred_frames, gt_frames) if r and p == g)
    hits = sum(1 for p, g in zip(pred_frames, gt_frames) if p == g)
    music_frames = sum(music)
    return {
        "selective_accuracy": retained_hits / retained_frames if retained_frames else None,
        "loss_rate": 1 - retained_frames / n if n else 0.0,
        "mean_confidence": conf_sum / conf_frames if conf_frames else None,
        "frame_accuracy": hits / n if n else 0.0,
        "music_coverage": sum(1 for r, m in zip(retained, music) if r and m) / music_frames if music_frames else None,
        "frames": n,
        "retained_frames": retained_frames,
        "retained_hits": retained_hits,
        "confidence_sum": conf_sum,
        "confidence_frames": conf_frames,
    }


def _selective_summary(per_item: dict[str, dict]) -> dict:
    """Agregados da métrica seletiva: média dos itens (como as outras métricas) e por tempo.

    `mean_*` pesa cada item igual; `pooled_*` soma os frames de todos os itens, que é o
    que descreve o conjunto de dados que sobra. Item sem frame mantido ou sem confidence
    fica fora da média de acerto/confiança (mas conta na perda).
    """
    def mean(key: str) -> float | None:
        vals = [v[key] for v in per_item.values() if v.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    tot = {k: sum(v.get(k, 0) for v in per_item.values())
           for k in ("frames", "retained_frames", "retained_hits", "confidence_sum", "confidence_frames")}
    return {
        "mean_loss_rate": mean("loss_rate"),
        "mean_confidence": mean("mean_confidence"),
        "mean_frame_accuracy": mean("frame_accuracy"),
        "mean_music_coverage": mean("music_coverage"),
        "pooled_selective_accuracy": round(tot["retained_hits"] / tot["retained_frames"], 4) if tot["retained_frames"] else None,
        "pooled_loss_rate": round(1 - tot["retained_frames"] / tot["frames"], 4) if tot["frames"] else None,
        "pooled_mean_confidence": round(tot["confidence_sum"] / tot["confidence_frames"], 4) if tot["confidence_frames"] else None,
    }


def _detail_filename(seg_method: str, id_method: str, metric: str) -> str:
    suffix = "" if metric == "frame" else f"_{metric}"
    return f"{seg_method}_{id_method}{suffix}.json"


def _has_detail(entry: dict | None) -> bool:
    return isinstance(entry, dict) and isinstance(entry.get("segments"), list)


def _load_detail_items(path: Path, source_separation: str) -> dict[str, dict]:
    """Itens de um arquivo de detalhe anterior; ilegível ou de outra separação = ausente."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict) or data.get("source_separation", "none") != source_separation:
        return {}
    items = data.get("items")
    return items if isinstance(items, dict) else {}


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
    min_confidence: float | None = None,
    runs_dir: str | Path | None = None,
) -> dict:
    """Combina seg_method + id_method e mede o pipeline vs. ground truth.

    O identificador roda sobre as fronteiras produzidas por `seg_method`, de
    modo que ambas as etapas — segmentação e identificação — contribuem para o
    erro. É a única função que mede o pipeline end-to-end.

    `metric="frame"` (default) mede `frame_accuracy` (grade de `resolution`s,
    ponto central). `metric="majority"` mede `majority_vote_accuracy`: por
    trecho previsto, acerta se o rótulo bate com o do ground truth que mais
    tempo ocupa dentro daquele trecho — ver `majority_gt_label`. Além da acurácia
    registra `coverage` (fração de trechos previstos que contaram). Por padrão
    todos contam; `min_confidence` (com `metric="majority"` ou `"selective"`) permite
    abstenção — ver `majority_vote_stats` e `selective_stats`. `metric="selective"`
    mede o acerto só sobre o tempo que sobrou depois do filtro, junto da taxa de
    perda e da confiança média (`selective_accuracy`, `loss_rate`, `mean_confidence`).

    `seg_method="ground_truth"` usa as fronteiras do próprio ground truth como
    entrada da identificação (nenhum segmentador roda) — dá o teto do pipeline
    para um `id_method`: o quanto a identificação erra quando a segmentação é
    perfeita, na mesma métrica do pipeline real.

    Cache incremental: um `results/bench_pipeline_{seg}_{id}.json` anterior é
    reaproveitado item a item. `force=True` recalcula tudo; `force_items` só
    os listados. O cache é ciente da métrica: um item cujo registro não tem a
    chave da métrica pedida, ou medido com outro `min_confidence`, é recalculado
    (evita reaproveitar `frame_accuracy` quando se pede `majority`, ou um limiar
    diferente). Registros antigos sem `min_confidence` valem como `None`.

    `runs_dir`: além do resumo, grava `<runs_dir>/<seg>_<id>[_majority].json` com
    a predição de TODOS os trechos previstos de cada item (ver `segment_detail`).
    O retorno e o formato de `results/` não mudam. O cache de `results/` não tem
    detalhe por trecho, então com `runs_dir` um item só é reaproveitado se tiver
    entrada válida no arquivo de detalhe E no cache de `results/`; caso contrário
    é recalculado (e a entrada de `results/` vem do recálculo). Detalhes de itens
    fora desta rodada são preservados; um detalhe de outra `source_separation` é
    ignorado e substituído. `force`/`force_items` recalculam como de costume.
    """
    if metric not in METRIC_KEYS:
        raise ValueError(f"metric inválido: {metric!r} (use 'frame', 'majority' ou 'selective')")
    if min_confidence is not None and metric == "frame":
        raise ValueError("min_confidence só se aplica a metric='majority' ou 'selective'")
    metric_key = METRIC_KEYS[metric]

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

    runs_path: Path | None = None
    detail_items: dict[str, dict] = {}
    if runs_dir is not None:
        runs_path = Path(runs_dir) / _detail_filename(seg_method, id_method, metric)
        if not force:
            detail_items = _load_detail_items(runs_path, source_separation)

    per_item: dict[str, dict] = {}
    for item in items:
        cached_entry = cached.get(item.item_id)
        if (
            item.item_id not in force_items_set
            and cached_entry is not None
            and (runs_path is None or _has_detail(detail_items.get(item.item_id)))
            and metric_key in cached_entry
            and (metric == "frame" or cached_entry.get("min_confidence") == min_confidence)
            and (metric != "selective" or "retained_frames" in cached_entry)
        ):
            per_item[item.item_id] = cached_entry
            continue

        gt_result = item.ground_truth()
        effective_limit = effective_limit_for(gt_result.segments, limit)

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

        score, extra = score_item(metric, gt_triples, pred_triples, resolution, effective_limit, min_confidence)

        if runs_path is not None:
            detail_items[item.item_id] = {
                "effective_limit_sec": round(effective_limit, 1),
                "segments": [
                    segment_detail(gt_triples, seg.start_time, seg.end_time, seg.file, seg.confidence)
                    for seg in id_result.segments
                ],
            }

        per_item[item.item_id] = {
            metric_key: score,
            "effective_limit_sec": round(effective_limit, 1),
            "gt_segments": len(gt_result.segments),
            "pred_segments": len(seg_result.segments),
            **extra,
        }

    if runs_path is not None:
        runs_path.parent.mkdir(parents=True, exist_ok=True)
        runs_path.write_text(
            json.dumps(
                {
                    "seg_method": seg_method,
                    "id_method": id_method,
                    "source_separation": source_separation,
                    "items": detail_items,
                },
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )

    return summarize_pipeline(seg_method, id_method, source_separation, metric, min_confidence, per_item)


def score_item(
    metric: str,
    gt_triples: list[tuple],
    pred_triples: list[tuple],
    resolution: float,
    effective_limit: float,
    min_confidence: float | None,
) -> tuple[float | None, dict]:
    """Nota de um item para `metric` e os campos extras que entram no registro do item."""
    if metric == "majority":
        score, coverage = majority_vote_stats(gt_triples, pred_triples, min_confidence)
        return score, {"coverage": coverage, "min_confidence": min_confidence}
    if metric == "selective":
        stats = selective_stats(gt_triples, pred_triples, resolution, effective_limit, min_confidence)
        extra = {"min_confidence": min_confidence, **{k: v for k, v in stats.items() if k != "selective_accuracy"}}
        return stats["selective_accuracy"], extra
    gt_frames = frame_labels(gt_triples, resolution, effective_limit)
    pred_frames = frame_labels(pred_triples, resolution, effective_limit)
    return frame_accuracy(gt_frames, pred_frames), {}


def effective_limit_for(gt_segments, limit: float) -> float:
    """Limite de áudio de um item: o menor entre `limit` e o fim do último trecho do GT."""
    last_gt_end = max((s.end_time for s in gt_segments), default=0.0)
    return min(limit, last_gt_end) if last_gt_end > 0 else limit


def summarize_pipeline(
    seg_method: str,
    id_method: str,
    source_separation: str,
    metric: str,
    min_confidence: float | None,
    per_item: dict[str, dict],
) -> dict:
    """Resumo (média dos itens e campos da métrica) de `run_pipeline_benchmark`, a partir dos registros por item."""
    metric_key = METRIC_KEYS[metric]
    n = len(per_item)
    scores = [v[metric_key] for v in per_item.values() if v[metric_key] is not None]  # seletiva: item sem nada mantido não tem acerto
    mean_score = round(sum(scores) / len(scores), 4) if scores else None

    result = {
        "seg_method": seg_method,
        "id_method": id_method,
        "source_separation": source_separation,
        "metric": metric,
    }
    if metric in ("majority", "selective"):
        result["min_confidence"] = min_confidence
    result["items_evaluated"] = n
    result[f"mean_{metric_key}"] = mean_score
    if metric == "selective":
        result.update(_selective_summary(per_item))
    if metric == "majority":
        coverages = [v["coverage"] for v in per_item.values() if "coverage" in v]
        result["mean_coverage"] = round(sum(coverages) / len(coverages), 4) if coverages else None
    result["items"] = per_item
    return result
