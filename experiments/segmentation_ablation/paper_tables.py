"""Tabelas do paper (LaTeX, em inglês) e blocos extras da documentação, geradas dos mesmos `results/*.json`.

As três tabelas geradas por `mirbench update-readme` (segmentação, identificação, pipeline) ficam em `docs/results.md`; este script
gera a versão LaTeX delas e as tabelas novas (tetos de oráculo, descarte por confiança), que ficam entre marcadores
`<!-- mirbench:paper:... -->` em `docs/results.md` (`--readme`), e o resumo do `README.md` (`--summary`, bloco
`mirbench:paper:summary`). Tudo sai dos mesmos arquivos, então documentação e paper têm os mesmos números.

    python -m experiments.segmentation_ablation.paper_tables --tex-dir ../overleaf-fdg2027/tables --readme docs/results.md --summary README.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from experiments.segmentation_ablation.ceiling_table import _ci
from experiments.segmentation_ablation.paired_comparisons import compute_rows, md_paired
from mirbench.benchmark.pipeline import frame_accuracy, frame_labels
from mirbench.benchmark.report import _load_results

REPO = Path(__file__).resolve().parents[2]
EXP_RESULTS = Path(__file__).resolve().parent / "results"
MODE_NAMES = {"raw": "raw confidence", "minmax": "per-game min-max", "robust": "robust min-max (p5--p95)", "rank": "per-game rank"}
CEILING_SEGMENTERS = ("fixed_grid", "gated_grid", "energy", "self_similarity")
THRESHOLD_ROWS = (0.20, 0.30, 0.40, 0.50, 0.60)
PIPELINE_KEY = "mean_frame_accuracy"
MAX_REPORTED_LOSS = 0.90  # acima disso o acerto-alvo só é atingido com meia dúzia de trechos sobrando


def tt(name: str) -> str:
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def f3(v) -> str:
    return "--" if v is None else f"{v:.3f}"


def _table(caption: str, label: str, spec: str, header: str, rows: list[str], small: bool = False, tabcolsep: str | None = None) -> str:
    body = "\n".join(f"    {r}" if r.startswith("\\midrule") else f"    {r}\\\\" for r in rows)
    pre = "  \\small\n" if small else ""
    if tabcolsep:
        pre += f"  \\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n"
    return (f"\\begin{{table}}[!htbp]\n  \\centering\n  \\caption{{{caption}}}\n  \\label{{{label}}}\n{pre}  \\begin{{tabular}}{{{spec}}}\n    \\toprule\n"
            f"    {header}\\\\\n    \\midrule\n{body}\n  \\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


def _md(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


# ── carga ─────────────────────────────────────────────────────────────────────

def load_core(results_dir: Path) -> dict:
    seg = _load_results(results_dir, "bench_segmentation")
    ident = [d for d in _load_results(results_dir, "bench_identification") if d.get("source_separation", "none") == "none"]
    pipe = [d for d in _load_results(results_dir, "bench_pipeline") if d.get("source_separation", "none") == "none"]
    return {
        "segmentation": sorted(seg, key=lambda d: -d["mean"]["3.0s"]["f1"]),
        "identification": sorted(ident, key=lambda d: -d["mean_segment_accuracy"]),
        "frame": sorted([d for d in pipe if d.get("metric", "frame") == "frame"], key=lambda d: -d["mean_frame_accuracy"]),
        "majority": sorted([d for d in pipe if d.get("metric") == "majority"], key=lambda d: -d["mean_majority_vote_accuracy"]),
    }


def loss_components(comps: list[dict]) -> dict[str, float]:
    """Decompõe `1 - A*_C` em três perdas, cada uma em fração da duração do item e depois média dos itens (como `A*_C`).

    - `loss_silence`: tempo dentro de trechos previstos que não tem música no GT (silêncio, efeito, diálogo);
    - `loss_uncovered`: tempo de música do GT que não está em nenhum trecho previsto;
    - `loss_mixing`: tempo de música que está em trechos previstos mas não na faixa majoritária do trecho.
    A soma reproduz `1 - A*_C` a menos da amostragem da grade de 1 s (diferença observada de até 0,002).
    Pequenos negativos (sobreposição entre trechos do GT) são levados a zero."""
    def mean(key) -> float:
        return float(np.mean([max(key(c) / c["limit"], 0.0) for c in comps]))

    return {
        "loss_silence": mean(lambda c: c["silence_covered"]),
        "loss_uncovered": mean(lambda c: c["music_time"] - c["music_covered"]),
        "loss_mixing": mean(lambda c: c["music_covered"] - c["majority_time"]),
    }


def ceiling_summary(path: Path) -> dict[str, dict]:
    """Médias por segmentador (IC 95% sobre os itens) a partir de `ceiling_table.json`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for name, items in raw.items():
        comps = [v["comp"] for v in items.values()]
        tot = {k: sum(c[k] for c in comps) for k in ("music_time", "music_covered", "majority_time", "covered", "n_segments", "limit", "silence_covered")}
        out[name] = {
            "a_empty": _ci([v["a_empty"] for v in items.values()]), "a_track": _ci([v["a_track"] for v in items.values()]),
            "music_covered": tot["music_covered"] / max(tot["music_time"], 1e-9), "silence_covered": tot["silence_covered"] / max(tot["limit"], 1e-9),
            "purity": tot["majority_time"] / max(tot["music_covered"], 1e-9), "segments_per_item": tot["n_segments"] / len(items), "n_items": len(items),
            **loss_components(comps),
        }
    return out


# ── LaTeX ─────────────────────────────────────────────────────────────────────

def tex_segmentation(d: dict) -> str:
    n = d["segmentation"][0]["items_evaluated"]
    rows = []
    for e in d["segmentation"]:
        m05, m3 = e["mean"]["0.5s"], e["mean"]["3.0s"]
        rows.append(f"{tt(e['method'])} & {m05['precision']:.3f} & {m05['recall']:.3f} & {m05['f1']:.3f} & {m3['precision']:.3f} & {m3['recall']:.3f} & {m3['f1']:.3f}")
    return _table(f"Boundary detection of the segmentation methods on the {n} validated items (precision, recall and F1 with 0.5\\,s and 3\\,s tolerance windows).",
                  "tab:segmentation", "lcccccc", "Method & P@0.5s & R@0.5s & F1@0.5s & P@3s & R@3s & F1@3s", rows)


def music_time_accuracy(runs_dir: Path) -> dict[str, float]:
    """Acerto ponderado pelo tempo de música anotado, por identificador, sobre as fronteiras do GT.

    Por item: tempo dos segmentos certos / tempo de todos os segmentos anotados (o silêncio não entra); depois, média dos itens.
    Lê `runs/bench_identification_<método>.json` (rodadas sem separação de fontes)."""
    out: dict[str, float] = {}
    for path in sorted(Path(runs_dir).glob("bench_identification_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("source_separation", "none") != "none":
            continue
        per_item = []
        for item in data["items"].values():
            segs = item["segments"]
            total = sum(s["end_time"] - s["start_time"] for s in segs)
            if total > 0:
                per_item.append(sum(s["end_time"] - s["start_time"] for s in segs if s["correct"]) / total)
        if per_item:
            out[data["method"]] = float(np.mean(per_item))
    return out


def tex_identification(d: dict, time_acc: dict[str, float] | None = None) -> str:
    n = d["identification"][0]["items_evaluated"]
    time_acc = time_acc or {}
    rows = [f"{tt(e['method'])} & {e['mean_segment_accuracy']:.3f} & {f3(time_acc.get(e['method']))}" for e in d["identification"]]
    return _table(f"Identification on the ground-truth boundaries, over {n} items. Segment accuracy counts segments; "
                  "music-time accuracy counts the annotated music time labeled with the right track.",
                  "tab:identification", "lcc", "Method & Segment accuracy & Music-time accuracy", rows, small=True)


def tex_pipeline_frame(d: dict, ceilings: dict) -> str:
    n = d["frame"][0]["items_evaluated"]
    rows = []
    for e in d["frame"]:
        c = ceilings.get(e["seg_method"])
        a_c = c["a_track"][0] if c else None
        rows.append(f"{tt(e['seg_method'])} & {tt(e['id_method'])} & {e['mean_frame_accuracy']:.3f} & {f3(a_c)} & {f3(e['mean_frame_accuracy'] / a_c if a_c else None)}")
    return _table(f"End-to-end pipeline (segmenter followed by identifier) measured by timeline accuracy at 1\\,s resolution over {n} items. "
                  "The last two columns give the ceiling $A^{*}$ of the segmenter with a perfect classifier (Table~\\ref{tab:ceiling}) and the ratio of the measured accuracy to it.",
                  "tab:pipeline-frame", "llccc", "Segmenter & Identifier & Timeline accuracy & Ceiling $A^{*}$ & Ratio", rows)


def tex_pipeline_majority(d: dict) -> str:
    rows = [f"{tt(e['seg_method'])} & {tt(e['id_method'])} & {e['mean_majority_vote_accuracy']:.3f} & {f3(e.get('mean_coverage'))}" for e in d["majority"]]
    return _table("End-to-end pipeline measured by predicted-segment accuracy (a predicted segment is correct if its label is the annotated track that occupies most of it); coverage is 1.0 in all rows, i.e., no segment was discarded.",
                  "tab:pipeline-majority", "llcc", "Segmenter & Identifier & Predicted-segment accuracy & Coverage", rows)


def tex_seg_summary(d: dict, ceilings: dict) -> str:
    """Tabela da seção de segmentação: F1 de fronteiras, teto e decomposição da perda, por segmentador."""
    f1 = {e["method"]: e["mean"]["3.0s"]["f1"] for e in d["segmentation"]}
    segs = sorted((s for s in CEILING_SEGMENTERS if s in ceilings), key=lambda s: -ceilings[s]["a_track"][0])
    rows = [f"{tt(s)} & {f3(f1.get(s))} & {f3(ceilings[s]['a_track'][0])} & {f3(ceilings[s]['loss_silence'])} & "
            f"{f3(ceilings[s]['loss_uncovered'])} & {f3(ceilings[s]['loss_mixing'])}" for s in segs]
    n = next(iter(ceilings.values()))["n_items"]
    return _table(f"Segmenters on {n} items, ordered by ceiling $A^{{*}}$. "
                  "The last three columns split $1-A^{*}$ (shares of the video duration).",
                  "tab:seg-summary", "lccccc",
                  "Segmenter & Boundary F1 (3\\,s) & $A^{*}$ & Silence covered & Music uncovered & Track mixing", rows, small=True)


def gt_boundary_frame_accuracy(runs_dir: Path) -> dict[str, float]:
    """`frame_accuracy` de cada identificador com as fronteiras do GT como segmentação (média dos itens), a partir de `runs/`.

    É a métrica do pipeline com segmentação perfeita: o silêncio sem trecho conta como certo, como em `frame_accuracy`.
    Reproduz a tabela "Segmentação perfeita" de `ceiling_table.md`."""
    out: dict[str, float] = {}
    for path in sorted(Path(runs_dir).glob("bench_identification_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("source_separation", "none") != "none":
            continue
        accs = []
        for item in data["items"].values():
            limit = item["effective_limit_sec"]
            gt = [(s["start_time"], s["end_time"], s["gt"]) for s in item["segments"]]
            pred = [(s["start_time"], s["end_time"], s["pred"]) for s in item["segments"]]
            accs.append(frame_accuracy(frame_labels(gt, 1.0, limit), frame_labels(pred, 1.0, limit)))
        if accs:
            out[data["method"]] = float(np.mean(accs))
    return out


PIPELINE_IDENTIFIERS = ("nmfp", "dejavu_tuned", "dejavu", "chroma", "encodec", "imagebind")


def tex_pipeline_matrix(d: dict, ceilings: dict, gt_acc: dict[str, float] | None = None) -> str:
    """Pipeline segmentador x identificador: timeline accuracy (`frame_accuracy`) e predicted-segment accuracy (`majority_vote_accuracy`).

    Cada medida é um bloco da tabela, com o teto do segmentador e a linha das fronteiras anotadas (segmentação perfeita)."""
    ids = PIPELINE_IDENTIFIERS
    frame = {(e["seg_method"], e["id_method"]): e["mean_frame_accuracy"] for e in d["frame"]}
    major = {(e["seg_method"], e["id_method"]): e["mean_majority_vote_accuracy"] for e in d["majority"] if e.get("min_confidence") is None}
    seg_acc = {e["method"]: e["mean_segment_accuracy"] for e in d["identification"]}
    segs = sorted((s for s in CEILING_SEGMENTERS if s in ceilings), key=lambda s: -frame.get((s, ids[0]), -1.0))
    n_cols = 2 + len(ids) - 1

    def block(values: dict, ceiling: bool, perfect: dict | None) -> list[str]:
        rows = [f"{tt(s)} & {f3(ceilings[s]['a_track'][0]) if ceiling else '--'} & " + " & ".join(f3(values.get((s, i))) for i in ids) for s in segs]
        if perfect:
            rows.append(f"Annotated boundaries & {'1.000' if ceiling else '--'} & " + " & ".join(f3(perfect.get(i)) for i in ids))
        return rows

    rows = [f"\\multicolumn{{{n_cols + 1}}}{{l}}{{\\emph{{Timeline accuracy}}}}"] + block(frame, True, gt_acc)
    rows += ["\\midrule", f"\\multicolumn{{{n_cols + 1}}}{{l}}{{\\emph{{Predicted-segment accuracy}}}}"] + block(major, False, seg_acc)
    n = next(iter(ceilings.values()))["n_items"]
    header = "Segmenter & $A^{*}$ & " + " & ".join(f"\\texttt{{{i.replace('_', chr(92) + '_')}}}" for i in ids)
    return _table(f"End-to-end pipeline (segmenter followed by identifier) over {n} items, with two measures. Predicted-segment accuracy counts a predicted segment as correct "
                  "when its label is the annotated track that occupies most of it. $A^{*}$ is the ceiling of the segmenter with a perfect classifier. "
                  "Annotated boundaries gives each identifier with perfect segmentation: measured like the pipeline, the unannotated time (about 12\\% of the videos) counts as correct in the timeline accuracy, "
                  "so these values are higher than the music-time accuracy of Table~\\ref{tab:identification}; for the predicted-segment accuracy they are the segment accuracy of that table. "
                  "A dash means the pair was not run.",
                  "tab:pipeline", "l" + "c" * (len(ids) + 1), header, rows, small=True, tabcolsep="4pt")


def tex_ceiling(ceilings: dict) -> str:
    n = next(iter(ceilings.values()))["n_items"]
    rows = []
    for name in CEILING_SEGMENTERS:
        if name in ceilings:
            c = ceilings[name]
            rows.append(f"{tt(name)} & {c['a_empty'][0]:.3f} & {c['a_track'][0]:.3f} & {c['loss_silence']:.3f} & {c['loss_uncovered']:.3f} & {c['loss_mixing']:.3f}")
    return _table(f"Ceilings of each segmenter with a perfect classifier (mean over {n} items). $A^{{*}}_{{\\varnothing}}$ lets the oracle answer ``no music'' for segments without music; $A^{{*}}$ does not. "
                  "The last three columns split $1-A^{*}$ (shares of the item duration).",
                  "tab:ceiling", "lccccc", "Segmenter & $A^{*}_{\\varnothing}$ & $A^{*}$ & Silence cov. & Music uncov. & Track mixing", rows, small=True)


def _row_at(res: dict, mode: str, threshold: float) -> dict:
    return res["curves"][mode][int(np.argmin(np.abs(np.array(res["thresholds"]) - threshold)))]


def tex_min_confidence(res: dict, pipeline_name: str) -> str:
    n = res["n_items"]
    rows = []
    none = res["curves"]["raw"][0]
    rows.append(f"no filter & -- & {none['pooled_accuracy']:.3f} & {none['pooled_loss']:.3f} & {none['mean_confidence']:.3f} & {none['frame_accuracy']:.3f}")
    for mode in ("raw", "minmax"):
        for t in THRESHOLD_ROWS:
            r = _row_at(res, mode, t)
            rows.append(f"{MODE_NAMES[mode]} & {t:.2f} & {r['pooled_accuracy']:.3f} & {r['pooled_loss']:.3f} & {r['mean_confidence']:.3f} & {r['frame_accuracy']:.3f}")
    return _table(f"Discarding low-confidence segments in the {pipeline_name} pipeline ({n} items). Answered-time accuracy is the share of the answered seconds that are labeled correctly; "
                  "the unanswered share is the part of the item duration left without an answer (it includes the time the segmenter already leaves uncovered); confidence is the mean over the answered seconds "
                  "(raw scale); timeline accuracy is the usual metric over the whole video, where a discarded second counts as no music. Both measures are pooled over time.",
                  "tab:min-confidence", "llcccc", "Confidence & Threshold & Answered-time acc. & Unanswered share & Mean conf. & Timeline acc.", rows, small=True)


def tex_matched_loss(res: dict) -> str:
    rows = []
    for target, per_mode in res["matched"].items():
        raw, mm = per_mode["raw"]["accuracy"], per_mode["minmax"]
        rows.append(f"{float(target):.2f} & {raw:.3f} & {mm['accuracy']:.3f} & {mm['diff_vs_raw']:+.3f} [{mm['ci'][0]:+.3f}, {mm['ci'][1]:+.3f}]")
    return _table("Answered-time accuracy at the same unanswered share, with the raw confidence and with the confidence rescaled per game (smallest value of the game $\\mapsto$ 0, largest $\\mapsto$ 1) "
                  "before the cut. The last column is the difference with a 95\\% bootstrap interval over items.",
                  "tab:matched-loss", "lccc", "Unanswered share & Raw & Min-max & Difference [95\\% CI]", rows)


def tex_loss_for_accuracy(res: dict) -> str:
    rows = []
    for a, _ in sorted(((float(k), k) for k in next(iter(res["loss_for_accuracy"].values())))):
        cells = []
        for mode in ("raw", "minmax", "robust"):
            v = res["loss_for_accuracy"][mode][str(a)] if str(a) in res["loss_for_accuracy"][mode] else res["loss_for_accuracy"][mode][f"{a:g}"]
            cells.append("--" if v is None else f"{v:.3f} ({(1 - v) * res['total_hours']:.1f}\\,h)")
        rows.append(f"{a:.2f} & " + " & ".join(cells))
    return _table(f"Unanswered share needed to reach a target answered-time accuracy, and the hours left (of {res['total_hours']:.1f}\\,h in total).",
                  "tab:loss-for-accuracy", "lccc", "Target answered-time accuracy & Raw & Min-max & Robust min-max", rows)


def load_all_normalizations(exp: Path) -> list[dict]:
    """Ablations por pipeline (`confidence_normalization_<seg>_<id>.json`), com `seg`/`id` extraídos do nome do arquivo."""
    out = []
    for path in sorted(exp.glob("confidence_normalization_*.json")):
        stem = path.stem[len("confidence_normalization_"):]
        seg = next((s for s in CEILING_SEGMENTERS if stem.startswith(s + "_")), None)
        if seg is None:
            continue
        out.append({"seg": seg, "id": stem[len(seg) + 1:], "res": json.loads(path.read_text(encoding="utf-8"))})
    out.sort(key=lambda e: -e["res"]["curves"]["raw"][0]["pooled_accuracy"])
    return out


def _loss_for(res: dict, mode: str, target: float) -> float | None:
    d = res["loss_for_accuracy"][mode]
    return d.get(str(target), d.get(f"{target:g}"))


def _all_pipeline_cells(e: dict, tex: bool) -> list[str]:
    res = e["res"]
    none = res["curves"]["raw"][0]
    m = res["matched"]["0.3"]
    cells = [f"{none['pooled_accuracy']:.3f}", f"{none['pooled_loss']:.3f}", f"{m['raw']['accuracy']:.3f}", f"{m['minmax']['accuracy']:.3f}"]
    for target in (0.85, 0.90):
        v = _loss_for(res, "minmax", target)
        cells.append("--" if v is None else f"{v:.3f} ({(1 - v) * res['total_hours']:.1f}\\,h)" if tex else f"{v:.3f} ({(1 - v) * res['total_hours']:.1f} h)")
    return cells


def tex_min_confidence_all(entries: list[dict]) -> str:
    rows = [f"{tt(e['seg'])} & {tt(e['id'])} & " + " & ".join(_all_pipeline_cells(e, True)) for e in entries]
    hours = entries[0]["res"]["total_hours"]
    return _table("Confidence-based abstention in every pipeline (answered-time accuracy, pooled over the items). "
                  "Acc. and Unans.: answered-time accuracy and unanswered share when nothing is discarded by confidence (the unanswered share is then only what the segmenter leaves uncovered). "
                  "Raw and Min-max: accuracy at an unanswered share of 0.30 with the raw confidence and with the per-game min-max. "
                  f"$L_{{a}}$: unanswered share needed with the min-max to reach accuracy $a$, and the hours left (of {hours:.1f}\\,h); ``--'' means the target is never reached.",
                  "tab:min-confidence-all", "llcccccc",
                  "Segmenter & Identifier & Acc. & Unans. & Raw & Min-max & $L_{0.85}$ & $L_{0.90}$",
                  rows, small=True)


def tex_abstention(entries: list[dict]) -> str:
    """Perda de tempo necessária para chegar a 0,85 e 0,90 de acerto, com a confiança crua e com a min-max por jogo, em cada pipeline."""
    def cell(res: dict, mode: str, target: float) -> str:
        loss = _loss_for(res, mode, target)
        return f3(loss if loss is not None and loss <= MAX_REPORTED_LOSS else None)

    rows = []
    for e in entries:
        res = e["res"]
        none = res["curves"]["raw"][0]
        rows.append(f"{tt(e['seg'])} & {tt(e['id'])} & {none['pooled_accuracy']:.3f} & " + " & ".join(
            cell(res, mode, target) for target in (0.85, 0.90) for mode in ("raw", "minmax")))
    hours = entries[0]["res"]["total_hours"]
    return _table("Discarding low-confidence segments in every pipeline. Accuracy: answered-time accuracy when nothing is discarded by confidence. "
                  f"The last columns give the unanswered share (of the {hours:.1f}\\,h of video) needed to reach an answered-time accuracy of 0.85 and 0.90, with the raw confidence and with the confidence rescaled per game (min-max); "
                  "a dash means the target is not reached unless more than 90\\% of the video is discarded.",
                  "tab:abstention", "llccccc",
                  "Segmenter & Identifier & Accuracy & \\multicolumn{2}{c}{Unanswered for 0.85} & \\multicolumn{2}{c}{Unanswered for 0.90} \\\\\n"
                  "    \\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
                  "     &  &  & Raw & Min-max & Raw & Min-max", rows, small=True)


def md_min_confidence_all(entries: list[dict]) -> str:
    rows = [[f"`{e['seg']}`", f"`{e['id']}`"] + _all_pipeline_cells(e, False) for e in entries]
    return ("**Descarte por confiança em todos os pipelines** (acerto do tempo mantido, por tempo; sem corte = nada descartado por confiança; "
            "perda 0,30 compara a confiança crua com a min-max por jogo; as duas últimas colunas são a perda necessária com a min-max para chegar a 0,85 e 0,90 de acerto, e as horas que sobram; `--` = o alvo nunca é atingido)\n\n"
            + _md(["segmentador", "identificador", "acerto sem corte", "perda sem corte", "acerto cru @0,30", "acerto min-max @0,30", "perda p/ 0,85", "perda p/ 0,90"], rows))


# ── documentação (markdown) ────────────────────────────────────────────────────────────────────

def md_ceiling(ceilings: dict) -> str:
    rows = [[f"`{n}`", f"{c['a_empty'][0]:.3f} ({c['a_empty'][1]:.3f}-{c['a_empty'][2]:.3f})", f"{c['a_track'][0]:.3f} ({c['a_track'][1]:.3f}-{c['a_track'][2]:.3f})",
             f"{c['loss_silence']:.3f}", f"{c['loss_uncovered']:.3f}", f"{c['loss_mixing']:.3f}"] for n, c in ceilings.items()]
    return ("**Tetos com classificador perfeito** (`frame_accuracy`, média dos itens, IC 95% por bootstrap; `A*_∅` deixa o oráculo responder \"sem música\", `A*_C` obriga a nomear uma faixa; "
            "as três últimas colunas decompõem `1 − A*_C`, em fração da duração do item)\n\n"
            + _md(["Segmentador", "A*_∅", "A*_C", "silêncio coberto", "música não coberta", "mistura de faixas"], rows))


def md_min_confidence(res: dict, pipeline_name: str) -> str:
    n = res["n_items"]
    none = res["curves"]["raw"][0]
    rows = [["sem filtro", "—", f"{none['pooled_accuracy']:.3f}", f"{none['pooled_loss']:.3f}", f"{none['mean_confidence']:.3f}", f"{none['frame_accuracy']:.3f}"]]
    for mode in ("raw", "minmax"):
        for t in THRESHOLD_ROWS:
            r = _row_at(res, mode, t)
            rows.append([MODE_NAMES[mode].replace("--", "–"), f"{t:.2f}", f"{r['pooled_accuracy']:.3f}", f"{r['pooled_loss']:.3f}", f"{r['mean_confidence']:.3f}", f"{r['frame_accuracy']:.3f}"])
    parts = [f"**Descarte por confiança no pipeline {pipeline_name}** ({n} itens; acerto e perda por tempo; a perda inclui o que o segmentador já deixa sem cobertura; confiança média na escala crua)\n",
             _md(["confiança", "limiar", "acerto", "perda", "confiança média", "frame_accuracy"], rows), "",
             "**Acerto à mesma perda total** (diferença da min-max por jogo contra a confiança crua, IC 95% por bootstrap sobre os itens)\n"]
    mrows = []
    for target, per_mode in res["matched"].items():
        mm = per_mode["minmax"]
        mrows.append([f"{float(target):.2f}", f"{per_mode['raw']['accuracy']:.3f}", f"{mm['accuracy']:.3f}", f"{mm['diff_vs_raw']:+.3f} ({mm['ci'][0]:+.3f} a {mm['ci'][1]:+.3f})"])
    parts += [_md(["perda", "crua", "min-max", "diferença"], mrows), "",
              f"**Quanto descartar para chegar a um acerto-alvo** (perda total e horas que sobram, de {res['total_hours']:.1f} h)\n"]
    lrows = []
    for a in sorted(float(k) for k in res["loss_for_accuracy"]["raw"]):
        cells = []
        for mode in ("raw", "minmax", "robust"):
            v = res["loss_for_accuracy"][mode].get(str(a), res["loss_for_accuracy"][mode].get(f"{a:g}"))
            cells.append("—" if v is None else f"{v:.3f} ({(1 - v) * res['total_hours']:.1f} h)")
        lrows.append([f"{a:.2f}"] + cells)
    parts.append(_md(["acerto-alvo", "crua", "min-max", "min-max robusta"], lrows))
    return "\n".join(parts)


SUMMARY_IDENTIFIERS = ("nmfp", "dejavu_tuned", "chroma")


def md_summary(core: dict, ceilings: dict) -> str:
    """Resumo do README: identificação nas fronteiras do GT e, por segmentador, F1 de fronteiras, teto e pipeline."""
    ident_rows = [[f"`{e['method']}`", f"{e['mean_segment_accuracy']:.3f}"] for e in core["identification"]]
    f1 = {e["method"]: e["mean"]["3.0s"]["f1"] for e in core["segmentation"]}
    pipe = {(e["seg_method"], e["id_method"]): e["mean_frame_accuracy"] for e in core["frame"]}
    segs = sorted({s for s, _ in pipe}, key=lambda s: -pipe.get((s, SUMMARY_IDENTIFIERS[0]), -1.0))

    def cell(v) -> str:
        return "—" if v is None else f"{v:.3f}"

    seg_rows = [[f"`{s}`", cell(f1.get(s)), cell(ceilings[s]["a_track"][0] if s in ceilings else None)]
                + [cell(pipe.get((s, i))) for i in SUMMARY_IDENTIFIERS] for s in segs]
    return ("**Identificação sobre as fronteiras do ground truth** (`segment_accuracy`)\n\n"
            + _md(["Identificador", "segment_accuracy"], ident_rows)
            + "\n\n**Pipeline completo por segmentador** (`frame_accuracy`; `teto` = `A*_C`, o máximo que o segmentador permite com classificador perfeito)\n\n"
            + _md(["Segmentador", "F1@3s", "teto"] + [f"`{i}`" for i in SUMMARY_IDENTIFIERS], seg_rows))


def replace_block(text: str, name: str, content: str) -> str:
    start, end = f"<!-- mirbench:paper:{name} -->", f"<!-- /mirbench:paper:{name} -->"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"marcador não encontrado no documento: {start}")
    return pattern.sub(lambda _m: f"{start}\n{content}\n{end}", text, count=1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paper_tables")
    parser.add_argument("--results-dir", default=str(REPO / "results"))
    parser.add_argument("--exp-results", default=str(EXP_RESULTS))
    parser.add_argument("--runs-dir", default=str(REPO / "runs"), help="runs/ com bench_identification_<método>.json (acerto ponderado pelo tempo)")
    parser.add_argument("--normalization", default="confidence_normalization_gated_grid_nmfp.json", help="JSON da ablation em --exp-results")
    parser.add_argument("--pipeline-name", default="`gated_grid` × `nmfp`")
    parser.add_argument("--tex-dir", default=None, help="Pasta de saída dos .tex (ex.: ../overleaf-fdg2027/tables)")
    parser.add_argument("--readme", default=None, help="Documento de resultados (docs/results.md) cujos blocos `mirbench:paper:*` serão regravados")
    parser.add_argument("--summary", default=None, help="README cujo bloco `mirbench:paper:summary` (resumo) será regravado")
    args = parser.parse_args(argv)

    core = load_core(Path(args.results_dir))
    exp = Path(args.exp_results)
    ceilings = ceiling_summary(exp / "ceiling_table.json")
    res = json.loads((exp / args.normalization).read_text(encoding="utf-8"))
    pipeline_tex = args.pipeline_name.replace("`", "").replace(" × ", " $\\times$ ").replace("_", "\\_")

    tables = {
        "tab_segmentation": tex_segmentation(core), "tab_identification": tex_identification(core, music_time_accuracy(Path(args.runs_dir)) if Path(args.runs_dir).is_dir() else None),
        "tab_pipeline_frame": tex_pipeline_frame(core, ceilings), "tab_pipeline_majority": tex_pipeline_majority(core),
        "tab_ceiling": tex_ceiling({k: v for k, v in ceilings.items() if k in CEILING_SEGMENTERS}),
        "tab_min_confidence": tex_min_confidence(res, pipeline_tex), "tab_matched_loss": tex_matched_loss(res),
        "tab_loss_for_accuracy": tex_loss_for_accuracy(res),
        "tab_seg_summary": tex_seg_summary(core, {k: v for k, v in ceilings.items() if k in CEILING_SEGMENTERS}),
    }
    all_norm = load_all_normalizations(exp)
    runs_dir = Path(args.runs_dir)
    gt_acc = gt_boundary_frame_accuracy(runs_dir) if runs_dir.is_dir() else None
    tables["tab_pipeline_matrix"] = tex_pipeline_matrix(core, {k: v for k, v in ceilings.items() if k in CEILING_SEGMENTERS}, gt_acc)
    if all_norm:
        tables["tab_min_confidence_all"] = tex_min_confidence_all(all_norm)
        tables["tab_abstention"] = tex_abstention(all_norm)
    if args.tex_dir:
        out = Path(args.tex_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, text in tables.items():
            (out / f"{name}.tex").write_text(text, encoding="utf-8")
            print(f"  {out / (name + '.tex')}")
    if args.readme:
        path = Path(args.readme)
        text = path.read_text(encoding="utf-8")
        text = replace_block(text, "ceiling", md_ceiling({k: v for k, v in ceilings.items() if k in CEILING_SEGMENTERS}))
        text = replace_block(text, "min-confidence", md_min_confidence(res, args.pipeline_name))
        if all_norm and "<!-- mirbench:paper:min-confidence-all -->" in text:
            text = replace_block(text, "min-confidence-all", md_min_confidence_all(all_norm))
        if "<!-- mirbench:paper:paired -->" in text:
            text = replace_block(text, "paired", md_paired(compute_rows(args.results_dir, args.exp_results)))
        path.write_text(text, encoding="utf-8")
        print(f"  {path}")
    if args.summary:
        path = Path(args.summary)
        text = replace_block(path.read_text(encoding="utf-8"), "summary", md_summary(core, ceilings))
        path.write_text(text, encoding="utf-8")
        print(f"  {path}")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    return 0


if __name__ == "__main__":
    sys.exit(main())
