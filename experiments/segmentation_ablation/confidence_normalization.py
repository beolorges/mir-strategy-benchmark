"""Ablation: normalizar a confiança por jogo antes do corte de confiança mínima.

A confiança do `nmfp` tem escala diferente em cada jogo (mediana dos acertos de 0,23 a 0,91), então um limiar global
descarta música certa de uns e deixa passar erro de outros. Aqui cada item tem a confiança reescalada com a distribuição
dos próprios trechos e só então se aplica o limiar:

- `raw`: confiança como veio (referência).
- `minmax`: menor confiança do item vira 0 e a maior vira 1.
- `robust`: o mesmo, depois de aparar os percentis 5 e 95 (uma janela extrema não define a escala).
- `rank`: fração do tempo do item com confiança estritamente menor. Descartar `rank < t` tira cerca de `t` do tempo de cada item.

Todas são monótonas dentro de um item: não mudam a ordem das janelas dele, só quanto cada item perde para um mesmo limiar.
Por isso a comparação justa é a **mesma perda total**, não o mesmo limiar: se a normalização ganha acerto a mesma perda, ela
distribuiu melhor o descarte entre os jogos. O acerto é o `selective_accuracy` (frames mantidos com rótulo certo / frames
mantidos), calculado por tempo entre todos os itens; os números por janela batem com `selective_stats` (testado).

A normalização usa a distribuição do item inteiro, então só vale quando o vídeo inteiro está disponível (offline).

    python -m experiments.segmentation_ablation.confidence_normalization --dataset D --detail runs/gated_grid_nmfp.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from mirbench.benchmark.pipeline import NO_MUSIC, frame_labels
from mirbench.dataset import load_dataset

MODES = ("raw", "minmax", "robust", "rank")
THRESHOLDS = tuple(np.round(np.arange(0.0, 1.0001, 0.01), 2))
HEADLINE_THRESHOLD = 0.30
MATCHED_LOSSES = (0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60)
TARGET_ACCURACIES = (0.80, 0.85, 0.90, 0.95)
ROBUST_PERCENTILES = (5, 95)


def normalize(conf: np.ndarray, dur: np.ndarray, mode: str) -> np.ndarray:
    """Confiança de um item reescalada por `mode`. Item constante fica todo em 1 (nada é descartado)."""
    conf = np.asarray(conf, dtype=float)
    if mode == "raw":
        return conf.copy()
    if mode == "rank":
        order = np.argsort(conf, kind="mergesort")
        below = np.zeros(len(conf))
        total = float(np.sum(dur))
        sorted_conf, sorted_dur = conf[order], np.asarray(dur, dtype=float)[order]
        cum = np.cumsum(sorted_dur)
        for i, c in enumerate(conf):
            lower = sorted_conf < c
            below[i] = cum[lower.sum() - 1] / total if lower.any() else 0.0
        return below
    if mode == "minmax":
        lo, hi = float(conf.min()), float(conf.max())
    elif mode == "robust":
        lo, hi = (float(np.percentile(conf, p)) for p in ROBUST_PERCENTILES)
    else:
        raise ValueError(f"modo de normalização inválido: {mode!r} (use {', '.join(MODES)})")
    if hi <= lo:
        return np.ones_like(conf)
    return (np.clip(conf, lo, hi) - lo) / (hi - lo)


def window_table(gt: list[tuple], segments: list[dict], limit: float, resolution: float = 1.0) -> dict:
    """Contagens de frames por trecho previsto, para qualquer subconjunto mantido sem refazer a grade.

    Vale para trechos que não se sobrepõem (o `gated_grid` não produz sobreposição); o frame fica com o primeiro
    trecho que o cobre, como em `frame_labels`.
    """
    gt_frames = np.array(frame_labels(gt, resolution, limit))
    n = len(gt_frames)
    centers = (np.arange(n) + 0.5) * resolution
    music = gt_frames != NO_MUSIC
    owner = np.full(n, -1)
    for j, s in enumerate(segments):
        free = (owner < 0) & (centers >= s["start_time"]) & (centers < s["end_time"])
        owner[free] = j
    k = len(segments)
    frames, hits, music_frames, silence_frames = (np.zeros(k) for _ in range(4))
    for j, s in enumerate(segments):
        m = owner == j
        frames[j] = m.sum()
        hits[j] = (gt_frames[m] == s["pred"]).sum()
        music_frames[j] = (music & m).sum()
        silence_frames[j] = (~music & m).sum()
    return {"n": n, "frames": frames, "hits": hits, "music": music_frames, "silence": silence_frames,
            "total_music": int(music.sum()), "total_silence": int((~music).sum())}


def stats_for_keep(table: dict, keep: np.ndarray) -> dict[str, float | None]:
    """Mesmas medidas de `selective_stats` para os trechos marcados em `keep`."""
    retained = float(table["frames"][keep].sum())
    hits = float(table["hits"][keep].sum())
    silence_left_out = table["total_silence"] - float(table["silence"][keep].sum())
    music_kept = float(table["music"][keep].sum())
    n = table["n"]
    return {
        "retained_frames": retained, "retained_hits": hits, "music_kept_frames": music_kept,
        "selective_accuracy": hits / retained if retained else None,
        "loss_rate": 1 - retained / n if n else 0.0,
        "frame_accuracy": (hits + silence_left_out) / n if n else 0.0,
        "music_coverage": music_kept / table["total_music"] if table["total_music"] else None,
    }


def accuracy_at_loss(retained: np.ndarray, hits: np.ndarray, frames: float, thresholds: np.ndarray, target: float) -> float:
    """Acerto por tempo quando a perda total é `target`, por interpolação linear ao longo do limiar crescente."""
    loss = 1 - np.asarray(retained, dtype=float) / frames
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.asarray(hits, dtype=float) / np.asarray(retained, dtype=float)
    ok = ~np.isnan(acc)
    return float(np.interp(target, loss[ok], acc[ok]))


def value_at_accuracy(value: np.ndarray, retained: np.ndarray, hits: np.ndarray, thresholds: np.ndarray, target: float) -> float | None:
    """`value` (uma curva ao longo do limiar) no primeiro ponto em que o acerto por tempo chega a `target`, por interpolação linear.

    `None` se o acerto nunca chega ao alvo.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.asarray(hits, dtype=float) / np.asarray(retained, dtype=float)
    prev = None
    for i in range(len(thresholds)):
        if np.isnan(acc[i]):
            continue
        if acc[i] >= target:
            if prev is None or acc[i] == acc[prev]:
                return float(value[i])
            frac = (target - acc[prev]) / (acc[i] - acc[prev])
            return float(value[prev] + frac * (value[i] - value[prev]))
        prev = i
    return None


def loss_at_accuracy(retained: np.ndarray, hits: np.ndarray, frames: float, thresholds: np.ndarray, target: float) -> float | None:
    """Menor perda total em que o acerto por tempo chega a `target`, por interpolação linear (`None` se nunca chega)."""
    loss = 1 - np.asarray(retained, dtype=float) / frames
    return value_at_accuracy(loss, retained, hits, thresholds, target)


def build_curves(gt_by_item: dict, detail: dict, thresholds=THRESHOLDS) -> dict:
    """Por modo e limiar: contagens por item (itens x limiares) e perda por item."""
    ids = sorted(gt_by_item)
    tables = {i: window_table(gt_by_item[i], detail[i]["segments"], detail[i]["effective_limit_sec"]) for i in ids}
    conf = {i: np.array([s["confidence"] for s in detail[i]["segments"]], dtype=float) for i in ids}
    dur = {i: np.array([s["end_time"] - s["start_time"] for s in detail[i]["segments"]]) for i in ids}
    out = {}
    for mode in MODES:
        norm = {i: normalize(conf[i], dur[i], mode) for i in ids}
        shape = (len(ids), len(thresholds))
        retained, hits, loss = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        music_kept = np.zeros(shape)
        frame_acc, coverage, conf_sum = np.zeros(shape), np.full(shape, np.nan), np.zeros(shape)
        for a, i in enumerate(ids):
            for b, t in enumerate(thresholds):
                keep = norm[i] >= t - 1e-12
                s = stats_for_keep(tables[i], keep)
                retained[a, b], hits[a, b], loss[a, b] = s["retained_frames"], s["retained_hits"], s["loss_rate"]
                frame_acc[a, b] = s["frame_accuracy"]
                music_kept[a, b] = s["music_kept_frames"]
                if s["music_coverage"] is not None:
                    coverage[a, b] = s["music_coverage"]
                conf_sum[a, b] = float((tables[i]["frames"][keep] * conf[i][keep]).sum())
        out[mode] = {"retained": retained, "hits": hits, "per_item_loss": loss, "frame_accuracy": frame_acc,
                     "music_coverage": coverage, "conf_sum": conf_sum, "music_kept": music_kept,
                     "frames": np.array([tables[i]["n"] for i in ids], dtype=float),
                     "music_total": np.array([tables[i]["total_music"] for i in ids], dtype=float), "ids": ids}
    return out


def _row(curve: dict, b: int) -> dict:
    retained, hits = curve["retained"][:, b], curve["hits"][:, b]
    per_item_acc = np.where(retained > 0, hits / np.where(retained > 0, retained, 1), np.nan)
    total = curve["frames"].sum()
    return {
        "pooled_accuracy": float(hits.sum() / retained.sum()) if retained.sum() else None,
        "pooled_loss": float(1 - retained.sum() / total),
        "item_accuracy": float(np.nanmean(per_item_acc)) if np.any(~np.isnan(per_item_acc)) else None,
        "item_loss": float(curve["per_item_loss"][:, b].mean()),
        "mean_confidence": float(curve["conf_sum"][:, b].sum() / retained.sum()) if retained.sum() else None,
        "frame_accuracy": float(curve["frame_accuracy"][:, b].mean()),
        "music_coverage": float(np.nanmean(curve["music_coverage"][:, b])),
        "loss_min": float(curve["per_item_loss"][:, b].min()), "loss_max": float(curve["per_item_loss"][:, b].max()),
    }


def run_ablation(gt_by_item: dict, detail: dict, n_boot: int = 2000, seed: int = 0, thresholds=THRESHOLDS) -> dict:
    thr = np.array(thresholds, dtype=float)
    curves = build_curves(gt_by_item, detail, thr)
    n_items = len(curves["raw"]["ids"])
    head = int(np.argmin(np.abs(thr - HEADLINE_THRESHOLD)))
    res = {"n_items": n_items, "headline_threshold": HEADLINE_THRESHOLD, "thresholds": thr.tolist(),
           "headline": {m: _row(curves[m], head) for m in MODES},
           "curves": {m: [_row(curves[m], b) for b in range(len(thr))] for m in MODES}}
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, n_items, size=(n_boot, n_items))
    matched = {}
    for target in MATCHED_LOSSES:
        per_mode = {}
        for m in MODES:
            c = curves[m]
            point = accuracy_at_loss(c["retained"].sum(0), c["hits"].sum(0), c["frames"].sum(), thr, target)
            boots = np.array([accuracy_at_loss(c["retained"][s].sum(0), c["hits"][s].sum(0), c["frames"][s].sum(), thr, target)
                              for s in samples])
            per_mode[m] = {"accuracy": point, "boots": boots}
        out = {}
        for m in MODES:
            diff = per_mode[m]["boots"] - per_mode["raw"]["boots"]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            out[m] = {"accuracy": per_mode[m]["accuracy"], "diff_vs_raw": per_mode[m]["accuracy"] - per_mode["raw"]["accuracy"],
                      "ci": (float(lo), float(hi))}
        matched[target] = out
    res["matched"] = matched
    total_frames = float(curves["raw"]["frames"].sum())
    res["total_hours"] = total_frames / 3600.0
    res["loss_for_accuracy"] = {
        m: {a: loss_at_accuracy(curves[m]["retained"].sum(0), curves[m]["hits"].sum(0), total_frames, thr, a) for a in TARGET_ACCURACIES}
        for m in MODES
    }
    # fração do tempo de música anotada (somado entre itens) que segue coberta por um trecho mantido quando o acerto chega ao alvo
    res["music_kept_for_accuracy"] = {
        m: {a: value_at_accuracy(curves[m]["music_kept"].sum(0) / curves[m]["music_total"].sum(), curves[m]["retained"].sum(0),
                                 curves[m]["hits"].sum(0), thr, a) for a in TARGET_ACCURACIES}
        for m in MODES
    }
    # a normalização só realoca a perda entre itens: quantos itens ganham acerto no limiar do cabeçalho?
    raw_item = curves["raw"]
    def item_accuracy(curve: dict, b: int) -> list:
        r, h = curve["retained"][:, b], curve["hits"][:, b]
        return [None if x == 0 else float(y / x) for x, y in zip(r, h)]

    res["items_at_headline"] = {
        m: {"better_loss_than_raw": int((curves[m]["per_item_loss"][:, head] < raw_item["per_item_loss"][:, head] - 1e-9).sum()),
            "per_item_loss": dict(zip(curves[m]["ids"], curves[m]["per_item_loss"][:, head].round(3).tolist())),
            "per_item_accuracy": dict(zip(curves[m]["ids"], item_accuracy(curves[m], head))),
            "per_item_accuracy_unfiltered": dict(zip(curves[m]["ids"], item_accuracy(curves[m], 0)))}
        for m in MODES
    }
    return res


def _f(v) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def build_report(name: str, res: dict) -> str:
    t = res["headline_threshold"]
    names = {"raw": "sem normalizar", "minmax": "min-max por jogo", "robust": "min-max robusta (p5–p95)", "rank": "ranking por jogo"}
    lines = [f"# Normalização da confiança por jogo: {name}", "",
             f"{res['n_items']} itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos "
             f"abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos "
             f"frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.", "",
             f"## Limiar {t:g} aplicado depois de normalizar", "",
             "| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | "
             "confiança média | `frame_accuracy` | música coberta |", "|---|---|---|---|---|---|---|---|---|"]
    for m in MODES:
        r = res["headline"][m]
        lines.append(f"| {names[m]} | {_f(r['pooled_accuracy'])} | {_f(r['pooled_loss'])} | {_f(r['item_accuracy'])} | {_f(r['item_loss'])} | "
                     f"{_f(r['loss_min'])}–{_f(r['loss_max'])} | {_f(r['mean_confidence'])} | {_f(r['frame_accuracy'])} | {_f(r['music_coverage'])} |")
    lines += ["", "Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. "
              "A comparação justa está abaixo.", "",
              "## Acerto à mesma perda total", "",
              "Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, "
              "com IC 95% por bootstrap sobre os itens (2.000 reamostragens).", "",
              "| perda | " + " | ".join(names[m] for m in MODES) + " |", "|---|" + "---|" * len(MODES)]
    for target, per_mode in res["matched"].items():
        cells = []
        for m in MODES:
            d = per_mode[m]
            cells.append(f"{d['accuracy']:.3f}" if m == "raw" else f"{d['accuracy']:.3f} ({d['diff_vs_raw']:+.3f}; {d['ci'][0]:+.3f} a {d['ci'][1]:+.3f})")
        lines.append(f"| {target:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "## Quanto descartar para chegar a um acerto-alvo", "",
              f"Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram "
              f"(de {res['total_hours']:.2f} h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.", "",
              "| acerto-alvo | " + " | ".join(names[m] for m in MODES) + " |", "|---|" + "---|" * len(MODES)]
    for a in TARGET_ACCURACIES:
        cells = []
        for m in MODES:
            v = res["loss_for_accuracy"][m][a]
            cells.append("—" if v is None else f"{v:.3f} ({(1 - v) * res['total_hours']:.2f} h)")
        lines.append(f"| {a:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "## Quanto da música anotada fica ao chegar ao acerto-alvo", "",
              "Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. "
              "Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.", "",
              "| acerto-alvo | " + " | ".join(names[m] for m in MODES) + " |", "|---|" + "---|" * len(MODES)]
    for a in TARGET_ACCURACIES:
        cells = []
        for m in MODES:
            v = res["music_kept_for_accuracy"][m][a]
            cells.append("—" if v is None else f"{v:.3f}")
        lines.append(f"| {a:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "## Perda por item no limiar do cabeçalho", "",
              "| item | " + " | ".join(names[m] for m in MODES) + " |", "|---|" + "---|" * len(MODES)]
    for item in sorted(res["items_at_headline"]["raw"]["per_item_loss"]):
        lines.append(f"| {item} | " + " | ".join(f"{res['items_at_headline'][m]['per_item_loss'][item]:.3f}" for m in MODES) + " |")
    items = res["items_at_headline"]
    order = sorted(items["raw"]["per_item_loss"], key=lambda i: -(items["minmax"]["per_item_accuracy"][i] or 0.0))
    lines += ["", f"## Acerto por item no limiar {t:g} (do que ficou)", "",
              "Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.", "",
              "| item | sem filtro | confiança crua | min-max | mantido (min-max) |", "|---|---|---|---|---|"]
    for item in order:
        kept = 1 - items["minmax"]["per_item_loss"][item]
        lines.append(f"| {item} | {_f(items['raw']['per_item_accuracy_unfiltered'][item])} | {_f(items['raw']['per_item_accuracy'][item])} | "
                     f"{_f(items['minmax']['per_item_accuracy'][item])} | {kept:.2f} |")
    return "\n".join(lines) + "\n"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def dump_json(res: dict, path: str | Path) -> None:
    """Grava o resultado da ablation (sem as amostras de bootstrap) para alimentar as tabelas do paper e do README."""
    Path(path).write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="confidence_normalization")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--detail", required=True, help="runs/<seg>_<id>.json gerado por bench-pipeline --runs-dir")
    parser.add_argument("--out", default=None)
    parser.add_argument("--boot", type=int, default=2000)
    args = parser.parse_args(argv)
    path = Path(args.detail)
    raw = json.loads(path.read_text(encoding="utf-8"))
    detail = raw.get("items", raw)
    gt = {i.item_id: [(s.start_time, s.end_time, s.file) for s in i.ground_truth().segments if s.end_time > s.start_time]
          for i in load_dataset(args.dataset) if i.item_id in detail}
    res = run_ablation(gt, detail, n_boot=args.boot)
    text = build_report(path.stem, res)
    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "results" / f"confidence_normalization_{path.stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    dump_json(res, out.with_suffix(".json"))
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
