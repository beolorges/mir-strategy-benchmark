"""Pipeline ponta a ponta com a melhor configuração do self_similarity (rodada 2) e o nmfp.

Previsão registrada ANTES de rodar (10/11/2026): frame_accuracy central ~0,66 (faixa plausível 0,62 a 0,69),
contra 0,664 da fixed_grid e 0,656 do self_similarity original. Só se afirma melhora se o IC 95% da diferença
pareada por item contra a fixed_grid excluir zero; caso contrário o resultado é "sem diferença comprovada".

Fluxo (retomável, um item por vez; o nmfp roda no WSL2):
    python -m experiments.segmentation_ablation.pipeline_check run    --dataset D
    python -m experiments.segmentation_ablation.pipeline_check report --dataset D

Os segmentos saem do cache de features do harness (sem refazer os ~70 min de segmentação).
O `nmfp` é configurado pelas variáveis de ambiente do mirbench (`MIRBENCH_NMFP_PYTHON`, `MIRBENCH_NMFP_CONFIG`,
`MIRBENCH_NMFP_EXTRACTION`; ver docs/installation.md, seção "Extra nmfp"); sem elas `identify_item` falha listando as que faltam.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from experiments.segmentation_ablation.evaluate import paired_bootstrap_ci
from experiments.segmentation_ablation.features import load_item_features
from experiments.segmentation_ablation.memcap import apply_memory_cap
from experiments.segmentation_ablation.variants import SegConfig
from mirbench.benchmark.identification import identify_item
from mirbench.benchmark.pipeline import (
    frame_accuracy, frame_labels, majority_gt_label, majority_vote_stats,
)
from mirbench.dataset import load_dataset
from mirbench.schemas import Segment, SegmentationResult

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / ".feature_cache"
OUT = HERE / "results" / "pipeline_selfsim_nmfp"
# a #1 da rodada 2 (também a escolha mais frequente na validação), fixada antes de olhar o pipeline
BEST = SegConfig(gate="G2", kernel="32", taper="gauss", feature="both", axis="fixed", peaks="P0")



def _detail(gt_triples, labeled, limit: float) -> list[dict]:
    rows = []
    for s in labeled:
        if s.end_time <= s.start_time:
            continue
        dur = s.end_time - s.start_time
        overlap: dict[str, float] = {}
        for gs, ge, lab in gt_triples:
            ov = min(s.end_time, ge) - max(s.start_time, gs)
            if ov > 0:
                overlap[lab] = overlap.get(lab, 0.0) + ov
        gt = majority_gt_label(gt_triples, s.start_time, s.end_time)
        rows.append({
            "start_time": s.start_time, "end_time": s.end_time, "pred": s.file, "confidence": s.confidence,
            "gt": gt, "correct": s.file == gt,
            "gt_purity": (max(overlap.values()) / dur) if overlap else 0.0, "gt_labels": len(overlap),
        })
    return rows


def run(args) -> int:
    if args.mem_cap_gb and not apply_memory_cap(args.mem_cap_gb):
        print("erro: não foi possível aplicar o teto de memória", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    seg_dump = {}
    for item in load_dataset(args.dataset):
        target = OUT / f"{item.item_id}.json"
        feats, limit = load_item_features(CACHE, item.item_id)
        pairs = feats.segment(BEST)
        feats.clear_similarity()
        seg_dump[item.item_id] = pairs
        if target.exists():
            print(f"{item.item_id}: já pronto", flush=True)
            continue
        seg = SegmentationResult(
            item_id=item.item_id, video_file=item.video_path.name, method="self_similarity_round2_best",
            segments=[Segment(start_time=s, end_time=e) for s, e in pairs],
        )
        print(f"{item.item_id}: identificando {len(pairs)} trechos (limite {limit:.0f} s)...", flush=True)
        result = identify_item(item, "nmfp", limit=limit, segmentation=seg)
        gt = item.ground_truth().segments
        gt_triples = [(s.start_time, s.end_time, s.file) for s in gt]
        detail = _detail(gt_triples, result.segments, limit)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps({"effective_limit_sec": limit, "segments": detail}, indent=1), encoding="utf-8")
        os.replace(tmp, target)  # o arquivo final só existe com o item completo
        print(f"{item.item_id}: ok", flush=True)
    (OUT / "segments.json").write_text(json.dumps(seg_dump), encoding="utf-8")
    missing = [i.item_id for i in load_dataset(args.dataset) if not (OUT / f"{i.item_id}.json").exists()]
    if missing:
        print("FALTAM:", ", ".join(missing), file=sys.stderr)
        return 1
    return 0


def _metrics(item, detail: dict) -> tuple[float, float]:
    limit = detail["effective_limit_sec"]
    gt_triples = [(s.start_time, s.end_time, s.file) for s in item.ground_truth().segments if s.end_time > s.start_time]
    pred = [(s["start_time"], s["end_time"], s["pred"], s["confidence"]) for s in detail["segments"]]
    frame = frame_accuracy(frame_labels(gt_triples, 1.0, limit), frame_labels(pred, 1.0, limit))
    majority = majority_vote_stats(gt_triples, pred, None)[0]
    return frame, majority


def report(args) -> int:
    items = load_dataset(args.dataset)
    new_f, new_m, n_seg = [], [], 0
    for item in items:
        detail = json.loads((OUT / f"{item.item_id}.json").read_text(encoding="utf-8"))
        f, m = _metrics(item, detail)
        new_f.append(f)
        new_m.append(m)
        n_seg += len(detail["segments"])
    new_f, new_m = np.array(new_f), np.array(new_m)

    def published(seg: str, kind: str) -> np.ndarray:
        name = f"bench_pipeline_{seg}_nmfp" + ("_majority" if kind == "m" else "") + ".json"
        data = json.loads((REPO / "results" / name).read_text(encoding="utf-8"))["items"]
        key = "frame_accuracy" if kind == "f" else "majority_vote_accuracy"
        return np.array([data[i.item_id][key] for i in items])

    lines = ["# self_similarity (melhor da rodada 2) x nmfp - pipeline ponta a ponta", "",
             f"{len(items)} itens, {n_seg} trechos. Previsão registrada antes: frame ~0,66 (0,62 a 0,69).", "",
             "| Segmentador | frame_accuracy | acerto por trecho (majority) |", "|---|---|---|"]
    ref = {s: (published(s, "f"), published(s, "m")) for s in ("fixed_grid", "self_similarity", "energy")}
    lines.append(f"| **melhor da rodada 2** | **{new_f.mean():.3f}** | **{new_m.mean():.3f}** |")
    for s, (f, m) in ref.items():
        lines.append(f"| {s} | {f.mean():.3f} | {m.mean():.3f} |")
    lines += ["", "## Diferença pareada por item (IC 95% por bootstrap)", ""]
    improved = False
    for s in ("fixed_grid", "self_similarity", "energy"):
        for kind, new, idx in (("frame_accuracy", new_f, 0), ("majority", new_m, 1)):
            mean, lo, hi = paired_bootstrap_ci(new, ref[s][idx])
            lines.append(f"- contra {s}, {kind}: {mean:+.3f} (IC {lo:+.3f} a {hi:+.3f})")
            if s == "fixed_grid" and kind == "frame_accuracy":
                improved = lo > 0
    lines += ["", f"**Regra pré-declarada (IC contra a fixed_grid, frame_accuracy, exclui zero): "
                  f"{'MELHORA comprovada' if improved else 'sem diferença comprovada'}**"]
    per_item = ["", "## Por item (frame_accuracy)", "", "| item | melhor r2 | fixed_grid | self_similarity |", "|---|---|---|---|"]
    for i, item in enumerate(items):
        per_item.append(f"| {item.item_id} | {new_f[i]:.3f} | {ref['fixed_grid'][0][i]:.3f} | {ref['self_similarity'][0][i]:.3f} |")
    text = "\n".join(lines + per_item) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pipeline_check")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True)
        if name == "run":
            p.add_argument("--mem-cap-gb", type=float, default=6.0)
    args = parser.parse_args(argv)
    return {"run": run, "report": report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
