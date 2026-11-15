"""Simulação do descarte de janelas de baixa confiança sobre o detalhe por trecho de um pipeline (`runs/<seg>_<id>.json`).

Um trecho descartado fica sem cobertura, ou seja, vira "sem música" na grade de 1 s: acerta se o GT também não tem música
naquele quadro, erra se tinha. Para cada limiar mede a `frame_accuracy`, a precisão do que sobrou (tempo retido cujo rótulo
bate com o GT; o ruído de rótulo de um dataset construído com o que sobra), a cobertura da música e a fração do silêncio
descartado. O limiar também é escolhido deixando um item de fora, para não reportar um ótimo em amostra.

    python -m experiments.segmentation_ablation.confidence_discard --dataset D --detail runs/gated_grid_nmfp.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from experiments.segmentation_ablation.evaluate import paired_bootstrap_ci
from mirbench.benchmark.pipeline import NO_MUSIC, frame_labels
from mirbench.dataset import load_dataset

REPO = Path(__file__).resolve().parents[2]
QUANTILES = (0, .02, .05, .08, .10, .12, .15, .20, .25, .30, .40, .50)
DISCARD_FRACTIONS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)


def confidences(segments: list[dict]) -> np.ndarray:
    """Confiança de cada trecho; `None` (o método não produz medida) vale -1, o primeiro a ser descartado."""
    return np.array([-1.0 if s["confidence"] is None else float(s["confidence"]) for s in segments])


def evaluate_keep(gt: list[tuple[float, float, str]], segments: list[dict], keep: np.ndarray, limit: float) -> dict[str, float]:
    """Contagens em quadros de 1 s para um conjunto de trechos mantidos."""
    gt_frames = np.array(frame_labels(gt, 1.0, limit))
    kept = [(s["start_time"], s["end_time"], s["pred"]) for s, k in zip(segments, keep) if k]
    pred = np.array(frame_labels(kept, 1.0, limit))
    retained = pred != NO_MUSIC
    music = gt_frames != NO_MUSIC
    hit = pred == gt_frames
    return {
        "frames": float(len(gt_frames)), "hits": float(hit.sum()), "retained": float(retained.sum()),
        "retained_hits": float((retained & hit).sum()), "music": float(music.sum()),
        "music_retained": float((retained & music).sum()), "silence": float((~music).sum()),
        "silence_discarded": float(((~retained) & (~music)).sum()),
    }


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    """Média dos itens para `frame_accuracy`; as demais, agregadas por tempo sobre todos os itens."""
    tot = {k: sum(r[k] for r in rows) for k in rows[0]}
    return {
        "frame_accuracy": float(np.mean([r["hits"] / r["frames"] for r in rows])),
        "precision": tot["retained_hits"] / max(tot["retained"], 1.0),
        "music_coverage": tot["music_retained"] / max(tot["music"], 1.0),
        "silence_discarded": tot["silence_discarded"] / max(tot["silence"], 1.0),
        "retained": tot["retained"] / tot["frames"],
    }


def threshold_for_fraction(segments: list[dict], fraction: float) -> float:
    """Limiar que descarta os `fraction` (por tempo) trechos menos confiantes de um item."""
    if fraction <= 0:
        return -np.inf
    conf = confidences(segments)
    dur = np.array([s["end_time"] - s["start_time"] for s in segments])
    order = np.argsort(conf, kind="mergesort")
    cum = np.cumsum(dur[order]) / dur.sum()
    k = int(np.searchsorted(cum, fraction, side="right"))
    return -np.inf if k == 0 else float(conf[order][k - 1]) + 1e-9


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """P(escore de positivo > escore de negativo), com empates por posto médio aproximado (ordem estável)."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


SELECTIVE_THRESHOLDS = (None, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def selective_sweep(gt_by_item: dict[str, list], detail: dict[str, dict], thresholds=SELECTIVE_THRESHOLDS) -> list[dict]:
    """A métrica seletiva do pipeline (`selective_stats`) a cada limiar, sobre o detalhe gravado.

    Usa a mesma função do `bench-pipeline --metric selective`, então os números batem com os de uma
    rodada de pipeline com `--min-confidence` igual (sem reexecutar o identificador).
    """
    from mirbench.benchmark.pipeline import _selective_summary, selective_stats

    out = []
    for t in thresholds:
        per_item = {}
        for item_id, gt in gt_by_item.items():
            segs = detail[item_id]["segments"]
            triples = [(s["start_time"], s["end_time"], s["pred"], s["confidence"]) for s in segs]
            per_item[item_id] = selective_stats(gt, triples, 1.0, detail[item_id]["effective_limit_sec"], t)
        accs = [v["selective_accuracy"] for v in per_item.values() if v["selective_accuracy"] is not None]
        out.append({"threshold": t, "mean_selective_accuracy": float(np.mean(accs)) if accs else None,
                    "items_without_answer": len(per_item) - len(accs), **_selective_summary(per_item)})
    return out


def run_simulation(gt_by_item: dict[str, list], detail: dict[str, dict]) -> dict:
    ids = sorted(gt_by_item)
    segs = {i: detail[i]["segments"] for i in ids}
    limit = {i: detail[i]["effective_limit_sec"] for i in ids}

    def rows(threshold_of) -> list[dict[str, float]]:
        return [evaluate_keep(gt_by_item[i], segs[i], confidences(segs[i]) >= threshold_of(i), limit[i]) for i in ids]

    all_conf = np.concatenate([confidences(segs[i]) for i in ids])
    is_music = np.concatenate([[s["gt_labels"] > 0 for s in segs[i]] for i in ids]).astype(bool)
    correct = np.concatenate([[bool(s["correct"]) for s in segs[i]] for i in ids])
    out = {
        "n_items": len(ids), "n_windows": int(len(all_conf)),
        "silence_window_share": float((~is_music).mean()),
        "auc_music_detector": auc(all_conf, is_music), "auc_correctness": auc(all_conf[is_music], correct[is_music]),
        "median_conf": {"sem_musica": float(np.median(all_conf[~is_music])),
                        "certas": float(np.median(all_conf[is_music & correct])),
                        "erradas": float(np.median(all_conf[is_music & ~correct]))},
        "no_discard": summarize(rows(lambda i: -np.inf)),
    }
    grid = sorted({float(round(t, 4)) for t in np.quantile(all_conf, QUANTILES)})
    by_threshold = {t: rows(lambda i, t=t: t) for t in grid}
    out["global"] = [{"threshold": t, "discarded": 1 - summarize(r)["retained"], **summarize(r)} for t, r in by_threshold.items()]
    per_item = {t: np.array([x["hits"] / x["frames"] for x in r]) for t, r in by_threshold.items()}
    base = np.array([r["hits"] / r["frames"] for r in rows(lambda i: -np.inf)])
    held = []
    picks = []
    for h in range(len(ids)):
        keep = [k for k in range(len(ids)) if k != h]
        best = max(grid, key=lambda t: per_item[t][keep].mean())
        picks.append(best)
        held.append(per_item[best][h])
    mean, lo, hi = paired_bootstrap_ci(np.array(held), base)
    out["loio"] = {"frame_accuracy": float(np.mean(held)), "no_discard": float(base.mean()), "diff": mean, "ci": (lo, hi),
                   "thresholds": sorted(set(picks))}
    best_t = max(grid, key=lambda t: per_item[t].mean())
    out["best_in_sample"] = {"threshold": best_t, "frame_accuracy": float(per_item[best_t].mean())}
    out["relative"] = [{"fraction": q, **summarize(rows(lambda i, q=q: threshold_for_fraction(segs[i], q)))} for q in DISCARD_FRACTIONS]
    perfect = [evaluate_keep(gt_by_item[i], segs[i], np.array([s["gt_labels"] > 0 for s in segs[i]]), limit[i]) for i in ids]
    out["perfect_detector"] = summarize(perfect)
    out["selective"] = selective_sweep(gt_by_item, detail)
    return out


def build_report(name: str, res: dict) -> str:
    n = res["no_discard"]
    lines = [f"# Descarte por confiança: {name}", "",
             f"{res['n_items']} itens, {res['n_windows']} janelas; {res['silence_window_share']:.3f} das janelas não têm música no GT.",
             f"AUC da confiança como detector de música: {res['auc_music_detector']:.3f}; como detector de acerto (só janelas com música): "
             f"{res['auc_correctness']:.3f}.",
             f"Confiança mediana: sem música {res['median_conf']['sem_musica']:.3f}, com música certas {res['median_conf']['certas']:.3f}, "
             f"erradas {res['median_conf']['erradas']:.3f}.", "",
             f"Sem descarte: frame_accuracy {n['frame_accuracy']:.3f}, precisão do retido {n['precision']:.3f}, "
             f"cobre a música {n['music_coverage']:.3f}.", "",
             "## Limiar global de confiança", "",
             "| limiar | tempo descartado | frame_accuracy | precisão | cobre a música | silêncio descartado |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['threshold']:.3f} | {r['discarded']:.3f} | {r['frame_accuracy']:.3f} | {r['precision']:.3f} | "
              f"{r['music_coverage']:.3f} | {r['silence_discarded']:.3f} |" for r in res["global"]]
    lo = res["loio"]
    lines += ["", f"Validação deixando um item de fora: frame_accuracy {lo['frame_accuracy']:.3f} contra {lo['no_discard']:.3f} sem descarte; "
              f"diferença pareada {lo['diff']:+.3f} (IC 95% {lo['ci'][0]:+.3f} a {lo['ci'][1]:+.3f}). "
              f"Melhor limiar em amostra (otimista): {res['best_in_sample']['threshold']:.3f}, frame_accuracy "
              f"{res['best_in_sample']['frame_accuracy']:.3f}.", "",
              "## Descarte relativo por item (os q% menos confiantes, por tempo)", "",
              "| q | frame_accuracy | precisão | cobre a música | silêncio descartado |", "|---|---|---|---|---|"]
    lines += [f"| {r['fraction']:.2f} | {r['frame_accuracy']:.3f} | {r['precision']:.3f} | {r['music_coverage']:.3f} | "
              f"{r['silence_discarded']:.3f} |" for r in res["relative"]]
    lines += ["", "## Métrica seletiva (`bench-pipeline --metric selective`)", "",
              "Grade de 1 s só sobre o tempo mantido. `acerto` = `selective_accuracy`, `perda` = fração do tempo descartada, "
              "`confiança média` = confidence média do que ficou. Colunas `mean_*`: média dos itens; `por tempo`: agregado de "
              "todos os frames. `frame_accuracy` é a métrica padrão com o descarte (o descartado vira sem música) e "
              "`música coberta` a fração da música do GT que ainda tem resposta.", "",
              "| limiar | acerto (itens) | perda (itens) | confiança média (itens) | acerto (por tempo) | perda (por tempo) | "
              "confiança média (por tempo) | frame_accuracy | música coberta |", "|---|---|---|---|---|---|---|---|---|"]

    def f(v):
        return "—" if v is None else f"{v:.3f}"

    lines += [f"| {'—' if r['threshold'] is None else format(r['threshold'], 'g')} | {f(r['mean_selective_accuracy'])} | "
              f"{f(r['mean_loss_rate'])} | {f(r['mean_confidence'])} | {f(r['pooled_selective_accuracy'])} | "
              f"{f(r['pooled_loss_rate'])} | {f(r['pooled_mean_confidence'])} | {f(r['mean_frame_accuracy'])} | "
              f"{f(r['mean_music_coverage'])} |" for r in res["selective"]]
    p = res["perfect_detector"]
    lines += ["", f"Referência: descartar exatamente as janelas sem música: frame_accuracy {p['frame_accuracy']:.3f}, precisão {p['precision']:.3f}."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="confidence_discard")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--detail", required=True, help="runs/<seg>_<id>.json gerado por bench-pipeline --runs-dir")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    path = Path(args.detail)
    raw = json.loads(path.read_text(encoding="utf-8"))
    detail = raw.get("items", raw)
    gt = {i.item_id: [(s.start_time, s.end_time, s.file) for s in i.ground_truth().segments if s.end_time > s.start_time]
          for i in load_dataset(args.dataset) if i.item_id in detail}
    text = build_report(path.stem, run_simulation(gt, detail))
    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "results" / f"confidence_discard_{path.stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
