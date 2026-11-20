"""Tabela de tetos por segmentador: o máximo de `frame_accuracy` com um classificador perfeito (`A*`).

O silêncio é uma classe do catálogo (ver `mirbench.silence`): o GT cobre todo o tempo anotado e o tempo que nenhum trecho
previsto cobre é silêncio. O oráculo dá a cada trecho previsto o rótulo de GT que mais tempo ocupa nele (música ou silêncio,
`majority_gt_label`) e `A*` é a `frame_accuracy` (grade de 1 s, ponto central) desse rótulo contra o GT.

`1 - A*` se decompõe em três perdas, em fração da duração do item (somam exatamente `1 - A*`):

- `music_uncovered`: música do GT que nenhum trecho previsto cobre (o tempo descoberto vira silêncio);
- `silence_mixing`: trecho que mistura silêncio e música, e o oráculo erra a parte minoritária;
- `track_mixing`: trecho com 2+ faixas, e o oráculo erra as minoritárias.

Também mede a razão `frame_accuracy real / A*` dos pipelines já medidos (`results/bench_pipeline_<seg>_<id>.json`) e a
`frame_accuracy` das identificações sobre o GT (`runs/bench_identification_<id>.json`).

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


COVERED = "\0covered"  # marca de quadro coberto por algum trecho previsto (nunca é um rótulo de GT)


def oracle_ceiling(gt: list[tuple[float, float, str]], pairs: list[tuple[float, float]], limit: float) -> dict[str, float]:
    """`A*` e a decomposição de `1 - A*`, em fração dos quadros de 1 s do item (ver o docstring do módulo)."""
    gt_frames = frame_labels(gt, 1.0, limit)
    n = len(gt_frames)
    if n == 0:
        return {"a_star": 0.0, "music_uncovered": 0.0, "silence_mixing": 0.0, "track_mixing": 0.0, "n_segments": float(len(pairs))}
    oracle = frame_labels([(s, e, majority_gt_label(gt, s, e)) for s, e in pairs], 1.0, limit)
    covered = frame_labels([(s, e, COVERED) for s, e in pairs], 1.0, limit)
    hits = music_uncovered = silence_mixing = track_mixing = 0
    for g, p, c in zip(gt_frames, oracle, covered):
        if g == p:
            hits += 1
        elif c != COVERED:
            music_uncovered += 1          # sem trecho: o quadro vira silêncio, e o GT tem música
        elif g == NO_MUSIC or p == NO_MUSIC:
            silence_mixing += 1
        else:
            track_mixing += 1
    return {"a_star": hits / n, "music_uncovered": music_uncovered / n, "silence_mixing": silence_mixing / n,
            "track_mixing": track_mixing / n, "n_segments": float(len(pairs))}


def gt_frame_accuracy(gt: list[tuple[float, float, str]], run_segments: list[dict], limit: float) -> float:
    """`frame_accuracy` do identificador sobre as fronteiras do GT (`runs/bench_identification_*.json`)."""
    pred = [(s["start_time"], s["end_time"], s["pred"]) for s in run_segments]
    return frame_accuracy(frame_labels(gt, 1.0, limit), frame_labels(pred, 1.0, limit))


def _ci(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    return paired_bootstrap_ci(arr, np.zeros_like(arr))


def build_table(per_item: dict[str, dict[str, dict]], pipeline: dict, gt_runs: dict) -> str:
    """Markdown a partir de `per_item[segmentador][item] = {a_star, music_uncovered, silence_mixing, track_mixing, n_segments}`."""
    lines = ["# Tetos por segmentador (classificador perfeito)", "",
             "`A*`: `frame_accuracy` (grade de 1 s) de um oráculo que dá a cada trecho previsto o rótulo de GT que mais tempo o ocupa "
             "(música ou silêncio); média dos itens, IC 95% por bootstrap sobre os itens. As três perdas são frações da duração do item e "
             "somam `1 - A*`.", "",
             "| Segmentador | A* | música não coberta | mistura silêncio-música | mistura de faixas | trechos/item |",
             "|---|---|---|---|---|---|"]
    for name, items in per_item.items():
        m, lo, hi = _ci([v["a_star"] for v in items.values()])
        mean = {k: float(np.mean([v[k] for v in items.values()])) for k in ("music_uncovered", "silence_mixing", "track_mixing", "n_segments")}
        lines.append(f"| `{name}` | {m:.3f} ({lo:.3f}-{hi:.3f}) | {mean['music_uncovered']:.3f} | {mean['silence_mixing']:.3f} "
                     f"| {mean['track_mixing']:.3f} | {mean['n_segments']:.1f} |")
    lines += ["", "## Razão entre o pipeline real e o teto `A*`", "",
              "| Segmentador | Identificador | A real | A* | A / A* |", "|---|---|---|---|---|"]
    for name, items in per_item.items():
        a_star = float(np.mean([v["a_star"] for v in items.values()]))
        for ident in PIPELINE_IDS:
            real = pipeline.get((name, ident))
            if real is not None:
                lines.append(f"| `{name}` | `{ident}` | {real:.3f} | {a_star:.3f} | {real / a_star:.3f} |")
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
            per_item[name][item.item_id] = oracle_ceiling(gt, pairs, limit)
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
    out.with_suffix(".json").write_text(json.dumps(per_item, indent=1), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
