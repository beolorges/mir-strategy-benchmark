"""Tabela de tetos por segmentador: o máximo de `frame_accuracy` com um classificador perfeito.

Dois tetos, conforme o que o oráculo pode responder em um trecho previsto:

- `A*_∅` (`a_empty`): o oráculo dá ao trecho o rótulo de GT majoritário e pode responder "sem música" quando o trecho não
  tem nenhuma sobreposição com o GT (convenção de `majority_gt_label`, a mesma de `evaluate.oracle_ceiling`).
- `A*_C` (`a_track`): o oráculo tem de nomear uma faixa em todo trecho previsto. É o único teto que um identificador de
  conjunto fechado do mirbench alcança, pois ele nunca responde "sem música"; só o segmentador pode deixar quadros
  sem cobertura. A diferença `A*_∅ - A*_C` é a margem de detecção de música.

Também mede a composição dos trechos (pureza, nº de faixas, duração) e a razão `frame_accuracy real / A*_C` dos pipelines já
medidos (`results/bench_pipeline_<seg>_<id>.json`) e das identificações sobre o GT (`runs/bench_identification_<id>.json`).

    python -m experiments.segmentation_ablation.ceiling_table --dataset D [--include-round2] [--out results/ceiling_table.md]

Os segmentos de `energy` e `self_similarity` vêm do cache de features do harness (equivalentes aos publicados: `run check`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from experiments.segmentation_ablation.evaluate import paired_bootstrap_ci
from experiments.segmentation_ablation.features import load_item_features
from experiments.segmentation_ablation.run import DEFAULT_CACHE, ENERGY_ONLY
from experiments.segmentation_ablation.variants import BASELINE, SegConfig
from mirbench.benchmark.pipeline import NO_MUSIC, frame_accuracy, frame_labels, majority_gt_label
from mirbench.dataset import load_dataset
from mirbench.segmentation.gated_grid import split_region

REPO = Path(__file__).resolve().parents[2]
NO_TRACK = "\0sem-faixa"  # rótulo do oráculo `A*_C` quando o trecho não tem música: nunca bate com o GT
MIN_OVERLAP_SEC = 1.0  # uma faixa só conta em um trecho se sobrepõe pelo menos isto
ROUND2_BEST = SegConfig(gate="G2", kernel="32", taper="gauss", feature="both", axis="fixed", peaks="P0")
IDENTIFIERS = ("nmfp", "dejavu_tuned", "dejavu", "chroma", "encodec", "imagebind")
PIPELINE_IDS = IDENTIFIERS  # pares segmentador x identificador já medidos (os que não existem são pulados)


def grid_pairs(limit: float, window_sec: float) -> list[tuple[float, float]]:
    """Mesmas janelas de `segment_fixed_grid`: de 0 a `limit`, o último trecho parcial é mantido."""
    pairs, start = [], 0.0
    while start < limit - 1e-6:
        pairs.append((start, min(start + window_sec, limit)))
        start += window_sec
    return pairs


def oracle_ceilings(gt: list[tuple[float, float, str]], pairs: list[tuple[float, float]], limit: float) -> tuple[float, float]:
    """`(A*_∅, A*_C)` em `frame_accuracy` (grade de 1 s, ponto central)."""
    gt_frames = frame_labels(gt, 1.0, limit)
    with_empty, tracks_only = [], []
    for start, end in pairs:
        label = majority_gt_label(gt, start, end)
        with_empty.append((start, end, label))
        tracks_only.append((start, end, NO_TRACK if label == NO_MUSIC else label))
    return (
        frame_accuracy(gt_frames, frame_labels(with_empty, 1.0, limit)),
        frame_accuracy(gt_frames, frame_labels(tracks_only, 1.0, limit)),
    )


def composition(gt: list[tuple[float, float, str]], pairs: list[tuple[float, float]], limit: float) -> dict[str, float]:
    """Somas em segundos (para agregar entre itens) sobre os trechos previstos, recortados em [0, limit]."""
    clipped = [(max(0.0, s), min(e, limit)) for s, e in pairs if min(e, limit) > max(0.0, s)]
    music_time = sum(max(0.0, min(e, limit) - max(s, 0.0)) for s, e, _ in gt)
    covered = in_music = majority = multi_time = 0.0
    n_multi = n_short = 0
    for s, e in clipped:
        overlap: dict[str, float] = {}
        for gs, ge, label in gt:
            ov = min(e, ge, limit) - max(s, gs)
            if ov > 0:
                overlap[label] = overlap.get(label, 0.0) + ov
        d = e - s
        covered += d
        in_music += sum(overlap.values())
        majority += max(overlap.values(), default=0.0)
        if sum(v >= MIN_OVERLAP_SEC for v in overlap.values()) >= 2:
            multi_time += d
            n_multi += 1
        n_short += d < 10.0
    return {
        "n_segments": float(len(clipped)), "limit": limit, "covered": covered, "music_time": music_time,
        "music_covered": in_music, "silence_covered": covered - in_music, "majority_time": majority,
        "multi_track_time": multi_time, "n_multi_track": float(n_multi), "n_short": float(n_short),
        "durations": [e - s for s, e in clipped],
    }


def gt_frame_accuracy(gt: list[tuple[float, float, str]], run_segments: list[dict], limit: float) -> float:
    """`frame_accuracy` do identificador sobre as fronteiras do GT (`runs/bench_identification_*.json`)."""
    pred = [(s["start_time"], s["end_time"], s["pred"]) for s in run_segments]
    return frame_accuracy(frame_labels(gt, 1.0, limit), frame_labels(pred, 1.0, limit))


def _ci(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    return paired_bootstrap_ci(arr, np.zeros_like(arr))


def build_table(per_item: dict[str, dict[str, dict]], pipeline: dict, gt_runs: dict) -> str:
    """Markdown a partir de `per_item[segmentador][item] = {a_empty, a_track, comp}`."""
    lines = ["# Tetos por segmentador (classificador perfeito)", "",
             "`frame_accuracy` em grade de 1 s, média dos itens (IC 95% por bootstrap sobre os itens).",
             "`A*_∅`: o oráculo pode responder \"sem música\" quando o trecho não tem música. `A*_C`: tem de nomear uma faixa",
             "(o que um identificador de conjunto fechado faz). `A*_∅ - A*_C` é a margem de detecção de música.", "",
             "| Segmentador | A*_∅ | A*_C | cobre a música | silêncio coberto | pureza | música em trechos com 2+ faixas | trechos/item | mediana (s) | trechos < 10 s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, items in per_item.items():
        a_e, a_c = [v["a_empty"] for v in items.values()], [v["a_track"] for v in items.values()]
        comps = [v["comp"] for v in items.values()]
        tot = {k: sum(c[k] for c in comps) for k in ("music_time", "music_covered", "majority_time", "multi_track_time",
                                                      "covered", "n_segments", "n_short", "limit", "silence_covered")}
        durs = np.concatenate([c["durations"] for c in comps]) if comps else np.array([])
        me, le, he = _ci(a_e)
        mc, lc, hc = _ci(a_c)
        lines.append(
            f"| `{name}` | {me:.3f} ({le:.3f}-{he:.3f}) | {mc:.3f} ({lc:.3f}-{hc:.3f}) "
            f"| {tot['music_covered'] / max(tot['music_time'], 1e-9):.3f} | {tot['silence_covered'] / max(tot['limit'], 1e-9):.3f} "
            f"| {tot['majority_time'] / max(tot['music_covered'], 1e-9):.3f} "
            f"| {tot['multi_track_time'] / max(tot['covered'], 1e-9):.3f} | {tot['n_segments'] / len(items):.1f} "
            f"| {float(np.median(durs)) if len(durs) else 0.0:.1f} | {tot['n_short'] / max(tot['n_segments'], 1):.3f} |")
    lines += ["", "Pureza = tempo na faixa majoritária / tempo de música dentro dos trechos. 'Música em trechos com 2+ faixas' é a "
              "fração do tempo coberto em trechos com 2+ faixas com sobreposição >= 1 s.", "",
              "## Razão entre o pipeline real e o teto `A*_C`", "",
              "| Segmentador | Identificador | A real | A*_C | A / A*_C |", "|---|---|---|---|---|"]
    for name, items in per_item.items():
        a_c = float(np.mean([v["a_track"] for v in items.values()]))
        for ident in PIPELINE_IDS:
            real = pipeline.get((name, ident))
            if real is not None:
                lines.append(f"| `{name}` | `{ident}` | {real:.3f} | {a_c:.3f} | {real / a_c:.3f} |")
    if gt_runs:
        lines += ["", "## Segmentação perfeita (fronteiras do GT, teto 1,000)", "", "| Identificador | frame_accuracy |", "|---|---|"]
        lines += [f"| `{i}` | {v:.3f} |" for i, v in gt_runs.items()]
    return "\n".join(lines) + "\n"


def _published_pipeline(results_dir: Path, names: list[str]) -> dict[tuple[str, str], float]:
    out = {}
    for seg in names:
        for ident in PIPELINE_IDS:
            path = results_dir / f"bench_pipeline_{seg}_{ident}.json"
            if path.exists():
                out[(seg, ident)] = float(json.loads(path.read_text(encoding="utf-8"))["mean_frame_accuracy"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ceiling_table")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    parser.add_argument("--results-dir", default=str(REPO / "results"))
    parser.add_argument("--runs-dir", default=str(REPO / "runs"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "ceiling_table.md"))
    parser.add_argument("--grid-windows", type=float, nargs="+", default=[10.0, 5.0, 20.0])
    parser.add_argument("--include-round2", action="store_true", help="inclui a melhor configuração da rodada 2 (exploratória)")
    args = parser.parse_args(argv)

    names = ["fixed_grid" if w == 10.0 else f"fixed_grid_{w:g}s" for w in args.grid_windows]
    names += ["gated_grid", "energy", "self_similarity"] + (["self_similarity_round2_best"] if args.include_round2 else []) + ["ground_truth"]
    per_item: dict[str, dict[str, dict]] = {n: {} for n in names}
    items = load_dataset(args.dataset)
    for item in items:
        feats, limit = load_item_features(args.cache_dir, item.item_id)
        gt = [(s.start_time, s.end_time, s.file) for s in item.ground_truth().segments if s.end_time > s.start_time]
        pairs_by_name = {n: grid_pairs(limit, w) for n, w in zip(names, args.grid_windows)}
        pairs_by_name["gated_grid"] = [w for start, end in feats.gate_regions("G0") for w in split_region(start, end)]
        pairs_by_name["energy"] = feats.segment(ENERGY_ONLY)
        pairs_by_name["self_similarity"] = feats.segment(BASELINE)
        if args.include_round2:
            pairs_by_name["self_similarity_round2_best"] = feats.segment(ROUND2_BEST)
        pairs_by_name["ground_truth"] = [(s, e) for s, e, _ in gt]
        feats.clear_similarity()
        for name, pairs in pairs_by_name.items():
            a_e, a_c = oracle_ceilings(gt, pairs, limit)
            per_item[name][item.item_id] = {"a_empty": a_e, "a_track": a_c, "comp": composition(gt, pairs, limit)}
        print(f"{item.item_id}: ok", flush=True)

    gt_runs: dict[str, float] = {}
    for ident in IDENTIFIERS:
        path = Path(args.runs_dir) / f"bench_identification_{ident}.json"
        if path.exists():
            runs = json.loads(path.read_text(encoding="utf-8"))["items"]
            accs = []
            for item in items:
                gt = [(s.start_time, s.end_time, s.file) for s in item.ground_truth().segments if s.end_time > s.start_time]
                accs.append(gt_frame_accuracy(gt, runs[item.item_id]["segments"], runs[item.item_id]["effective_limit_sec"]))
            gt_runs[ident] = float(np.mean(accs))
    table = build_table(per_item, _published_pipeline(Path(args.results_dir), names), gt_runs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table, encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps(
        {n: {i: {k: v for k, v in d.items() if k != "comp"} | {"comp": {k: v for k, v in d["comp"].items() if k != "durations"}}
             for i, d in its.items()} for n, its in per_item.items()}, indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
