"""Tabelas do paper (LaTeX, em inglês) e blocos da documentação, geradas dos mesmos `results/*.json`.

O ground truth só tem música; o tempo sem música anotada (silêncio, efeito, diálogo) conta como "silêncio" na pontuação por tempo e só
acerta quando nenhum trecho previsto o cobre (ver `mirbench.silence`). O paper tem três grupos de medidas:

1. o segmentador: `A*` (teto com classificador perfeito) e onde está a perda (`ceiling_table.py`);
2. o identificador com segmentação perfeita: `segment_accuracy` e acurácia ponderada pelo tempo (`bench_identification_*`), mais o
   heatmap de acerto por jogo e identificador;
3. o pipeline completo: `frame_accuracy` (1 s, segundo a segundo contra o GT), com o teto `A*` e a linha das fronteiras anotadas.

Os blocos `<!-- mirbench:paper:... -->` de `docs/results.md` (`--readme`) e o resumo do `README.md` (`--summary`) saem dos mesmos
arquivos, então documentação e paper têm os mesmos números.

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
CEILING_SEGMENTERS = ("fixed_grid", "gated_grid", "energy", "self_similarity")
PIPELINE_IDENTIFIERS = ("nmfp", "dejavu_tuned", "dejavu", "chroma", "encodec", "imagebind")
SUMMARY_IDENTIFIERS = ("nmfp", "dejavu_tuned", "chroma")
GAME_NAMES = {
    "capcoms-soccer-shootout": "Capcom's Soccer Shootout", "front-mission-gun-hazard": "Front Mission: Gun Hazard",
    "legend-of-zelda-the-a-link-to-the-past": "Zelda: A Link to the Past", "street-fighter-ii": "Street Fighter II",
    "f-zero": "F-Zero", "simcity": "SimCity", "doom": "Doom", "bust-a-move": "Bust-A-Move", "final-fantasy-iv": "Final Fantasy IV",
}
HEATMAP_MAX_SHADE = 65  # percentual de azul no valor 1,000 (mais que isso dificulta a leitura do número)


def tt(name: str) -> str:
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def f3(v) -> str:
    return "--" if v is None else f"{v:.3f}"


def game_name(item_id: str) -> str:
    return GAME_NAMES.get(item_id) or item_id.replace("-", " ").title()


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
    }


def ceiling_summary(path: Path) -> dict[str, dict]:
    """Por segmentador: `A*` (média dos itens com IC 95% sobre os itens) e as três perdas (média dos itens), de `ceiling_table.json`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for name, items in raw.items():
        vals = list(items.values())
        out[name] = {
            "a_star": _ci([v["a_star"] for v in vals]),
            **{k: float(np.mean([v[k] for v in vals])) for k in ("music_uncovered", "silence_mixing", "track_mixing")},
            "segments_per_item": float(np.mean([v["n_segments"] for v in vals])), "n_items": len(vals),
        }
    return out


def time_accuracy(runs_dir: Path) -> dict[str, float]:
    """Acerto ponderado pelo tempo, por identificador, sobre as fronteiras do GT (só música).

    Por item: tempo dos segmentos certos / tempo de todos os segmentos do GT; depois, média dos itens.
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


def gt_boundary_frame_accuracy_by_item(runs_dir: Path) -> dict[str, dict[str, float]]:
    """`frame_accuracy` por identificador e item com as fronteiras do GT como segmentação, a partir de `runs/`.

    É a métrica do pipeline com segmentação perfeita; o tempo sem segmento do GT conta como silêncio (sem música anotada)."""
    out: dict[str, dict[str, float]] = {}
    for path in sorted(Path(runs_dir).glob("bench_identification_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("source_separation", "none") != "none":
            continue
        per_item = {}
        for item_id, item in data["items"].items():
            limit = item["effective_limit_sec"]
            gt = [(s["start_time"], s["end_time"], s["gt"]) for s in item["segments"]]
            pred = [(s["start_time"], s["end_time"], s["pred"]) for s in item["segments"]]
            per_item[item_id] = frame_accuracy(frame_labels(gt, 1.0, limit), frame_labels(pred, 1.0, limit))
        if per_item:
            out[data["method"]] = per_item
    return out


def gt_boundary_frame_accuracy(runs_dir: Path) -> dict[str, float]:
    """Média dos itens de `gt_boundary_frame_accuracy_by_item`."""
    return {m: float(np.mean(list(v.values()))) for m, v in gt_boundary_frame_accuracy_by_item(runs_dir).items()}


def item_accuracy(results_dir: Path) -> dict[str, dict[str, float]]:
    """`segment_accuracy` por identificador e item (segmentação perfeita), de `results/bench_identification_*.json`."""
    out: dict[str, dict[str, float]] = {}
    for d in _load_results(results_dir, "bench_identification"):
        if d.get("source_separation", "none") != "none":
            continue
        out[d["method"]] = {i: v["segment_accuracy"] for i, v in d["items"].items()}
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


def tex_seg_summary(ceilings: dict) -> str:
    """Tabela da seção de segmentação: teto `A*` e onde está a perda, por segmentador (sem F1 de fronteiras: ver o parágrafo de métricas do paper)."""
    segs = sorted((s for s in CEILING_SEGMENTERS if s in ceilings), key=lambda s: -ceilings[s]["a_star"][0])
    rows = [f"{tt(s)} & {f3(ceilings[s]['a_star'][0])} & {f3(ceilings[s]['music_uncovered'])} & "
            f"{f3(ceilings[s]['silence_mixing'])} & {f3(ceilings[s]['track_mixing'])}" for s in segs]
    n = next(iter(ceilings.values()))["n_items"]
    return _table(f"Segmenters on {n} items, ordered by ceiling $A^{{*}}$. The last three columns split $1-A^{{*}}$ (shares of the video duration): "
                  "music that no segment covers, segments that mix music with time that has no annotated music (silence, effects, dialogue), and segments that mix tracks.",
                  "tab:seg-summary", "lcccc",
                  "Segmenter & $A^{*}$ & Music uncovered & Silence--music mixing & Track mixing", rows, small=True)


def tex_identification(d: dict) -> str:
    n = d["identification"][0]["items_evaluated"]
    rows = [f"{tt(e['method'])} & {e['mean_segment_accuracy']:.3f}" for e in d["identification"]]
    return _table(f"Identification on the ground-truth boundaries, over {n} items. Segment accuracy is the fraction of "
                  "annotated segments whose track is identified correctly.",
                  "tab:identification", "lc", "Method & Segment accuracy", rows, small=True)


def game_order(acc: dict[str, dict[str, float]], ids: tuple[str, ...] = PIPELINE_IDENTIFIERS) -> list[str]:
    """Jogos em ordem decrescente da média dos identificadores; é a ordem de todos os heatmaps por jogo (a do acerto com segmentação perfeita)."""
    ids = tuple(i for i in ids if i in acc)
    return sorted({g for i in ids for g in acc[i]}, key=lambda g: (-np.mean([acc[i][g] for i in ids if g in acc[i]]), g))


def tex_heatmap(acc: dict[str, dict[str, float]], ids: tuple[str, ...] = PIPELINE_IDENTIFIERS, caption: str | None = None,
                label: str = "tab:heatmap", order: list[str] | None = None, ceiling: dict[str, float] | None = None) -> str:
    """Acerto por jogo e identificador; a cor de cada célula cresce com o acerto. `order` fixa a ordem dos jogos (padrão: `game_order`).
    `ceiling` (jogo -> `A*` do segmentador) acrescenta uma coluna de teto antes dos identificadores."""
    ids = tuple(i for i in ids if i in acc)
    items = [g for g in (order if order is not None else game_order(acc, ids)) if any(g in acc[i] for i in ids)]

    def cell(v: float | None) -> str:
        if v is None:
            return "--"
        return f"\\cellcolor{{blue!{int(round(HEATMAP_MAX_SHADE * v))}}}{v:.3f}"

    ceil = ceiling or {}
    lead = (lambda g: f"{cell(ceil.get(g))} & ") if ceiling else (lambda g: "")
    rows = [f"{game_name(g)} & " + lead(g) + " & ".join(cell(acc[i].get(g)) for i in ids) for g in items]
    rows.append("\\midrule")
    rows.append("Mean & " + (f"{np.mean([ceil[g] for g in items if g in ceil]):.3f} & " if ceiling else "")
                + " & ".join(f"{np.mean([acc[i][g] for g in items if g in acc[i]]):.3f}" for i in ids))
    header = "Game & " + ("$A^{*}$ & " if ceiling else "") + " & ".join(tt(i) for i in ids)
    caption = caption or (f"Segment accuracy of each identifier on the ground-truth boundaries, by game (darker is higher). Games are ordered by the mean over identifiers; "
                          f"the last row is the mean over the {len(items)} games.")
    spec = "l" + ("c@{\\hspace{10pt}}" if ceiling else "") + "c" * len(ids)
    return _table(caption, label, spec, header, rows, small=True, tabcolsep="3pt")


PIPELINE_HEATMAP_SEG = "gated_grid"
PIPELINE_HEATMAP_TITLE = (f"**Pipeline `{PIPELINE_HEATMAP_SEG}` + cada identificador, por jogo** (`frame_accuracy`, grade de 1 s contra o GT inteiro; "
                          "`A*` é o teto do segmentador no jogo com classificador perfeito; jogos na mesma ordem do heatmap anterior)")


def pipeline_heatmap_caption(acc: dict[str, dict[str, float]], with_ceiling: bool = False) -> str:
    n = len({g for v in acc.values() for g in v})
    ceil = (f" $A^{{*}}$ is the ceiling of {tt(PIPELINE_HEATMAP_SEG)} on that game with a perfect classifier, so no cell in its row can exceed it."
            if with_ceiling else "")
    return (f"Timeline accuracy of the pipeline with {tt(PIPELINE_HEATMAP_SEG)} followed by each identifier, by game (darker is higher)."
            f"{ceil} Games are in the same order as in Table~\\ref{{tab:heatmap}}; the last row is the mean over the {n} games.")


def item_ceiling(path: Path, seg: str = PIPELINE_HEATMAP_SEG) -> dict[str, float]:
    """`A*` por item de um segmentador, de `ceiling_table.json`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {item: v["a_star"] for item, v in raw.get(seg, {}).items()}


def item_pipeline_accuracy(results_dir: Path, seg: str, ident: str) -> dict[str, float]:
    """`frame_accuracy` por item de um pipeline (segmentador, identificador), de `results/bench_pipeline_<seg>_<id>.json`."""
    for d in _load_results(results_dir, "bench_pipeline"):
        if (d.get("seg_method"), d.get("id_method")) == (seg, ident) and d.get("source_separation", "none") == "none" \
                and d.get("metric", "frame") == "frame":
            return {i: v["frame_accuracy"] for i, v in d["items"].items()}
    return {}


def pipeline_item_accuracy(results_dir: Path, seg: str = PIPELINE_HEATMAP_SEG, ids: tuple[str, ...] = PIPELINE_IDENTIFIERS) -> dict[str, dict[str, float]]:
    """`frame_accuracy` por identificador e item de um segmentador fixo (pares não rodados ficam de fora)."""
    out = {i: item_pipeline_accuracy(results_dir, seg, i) for i in ids}
    return {i: v for i, v in out.items() if v}


def tex_pipeline_matrix(d: dict, ceilings: dict, gt_acc: dict[str, float] | None = None) -> str:
    """Pipeline segmentador x identificador em timeline accuracy (`frame_accuracy`), com o teto do segmentador e as fronteiras anotadas."""
    ids = PIPELINE_IDENTIFIERS
    frame = {(e["seg_method"], e["id_method"]): e["mean_frame_accuracy"] for e in d["frame"]}
    segs = sorted((s for s in CEILING_SEGMENTERS if s in ceilings), key=lambda s: -frame.get((s, ids[0]), -1.0))
    rows = [f"{tt(s)} & {f3(ceilings[s]['a_star'][0])} & " + " & ".join(f3(frame.get((s, i))) for i in ids) for s in segs]
    if gt_acc:
        rows.append("\\midrule")
        rows.append("Annotated boundaries & 1.000 & " + " & ".join(f3(gt_acc.get(i)) for i in ids))
    n = next(iter(ceilings.values()))["n_items"]
    header = "Segmenter & $A^{*}$ & " + " & ".join(tt(i) for i in ids)
    return _table(f"End-to-end pipeline (segmenter followed by identifier) over {n} items, in timeline accuracy: each second of the video is compared with the ground truth, "
                  "where time without annotated music counts as silence and is correct only if no segment covers it. $A^{*}$ is the ceiling of the segmenter with a perfect classifier. "
                  "Annotated boundaries gives each identifier with perfect segmentation."
                  + (" A dash means the pair was not run." if any((s, i) not in frame for s in segs for i in ids) else ""),
                  "tab:pipeline", "l" + "c" * (len(ids) + 1), header, rows, small=True, tabcolsep="4pt")


# ── documentação (markdown) ────────────────────────────────────────────────────────────────────

def md_ceiling(ceilings: dict) -> str:
    rows = [[f"`{n}`", f"{c['a_star'][0]:.3f} ({c['a_star'][1]:.3f}-{c['a_star'][2]:.3f})", f"{c['music_uncovered']:.3f}",
             f"{c['silence_mixing']:.3f}", f"{c['track_mixing']:.3f}"] for n, c in ceilings.items()]
    return ("**Teto `A*` com classificador perfeito** (`frame_accuracy` de um oráculo que dá a cada trecho previsto o rótulo de GT majoritário, música ou silêncio (tempo sem música anotada); "
            "média dos itens, IC 95% por bootstrap; as três últimas colunas decompõem `1 − A*`, em fração da duração do item)\n\n"
            + _md(["Segmentador", "A*", "música não coberta", "mistura silêncio-música", "mistura de faixas"], rows))


def md_heatmap(acc: dict[str, dict[str, float]], ids: tuple[str, ...] = PIPELINE_IDENTIFIERS, title: str | None = None,
               order: list[str] | None = None, ceiling: dict[str, float] | None = None) -> str:
    ids = tuple(i for i in ids if i in acc)
    items = [g for g in (order if order is not None else game_order(acc, ids)) if any(g in acc[i] for i in ids)]
    ceil = ceiling or {}
    lead = (lambda g: [f3(ceil.get(g))]) if ceiling else (lambda g: [])
    rows = [[game_name(g)] + lead(g) + [f3(acc[i].get(g)) for i in ids] for g in items]
    rows.append(["**média**"] + ([f"{np.mean([ceil[g] for g in items if g in ceil]):.3f}"] if ceiling else [])
                + [f"{np.mean([acc[i][g] for g in items if g in acc[i]]):.3f}" for i in ids])
    title = title or "**Acerto por jogo com a segmentação perfeita** (`segment_accuracy` de cada identificador nas fronteiras do GT, só música; jogos em ordem decrescente da média)"
    return (title + "\n\n"
            + _md(["Jogo"] + (["A*"] if ceiling else []) + [f"`{i}`" for i in ids], rows))


def md_identification_time(core: dict, time_acc: dict[str, float], gt_acc: dict[str, float]) -> str:
    """Identificação com segmentação perfeita medida por tempo (as duas colunas além do `segment_accuracy` do bloco `results:identification`)."""
    rows = [[f"`{e['method']}`", f3(time_acc.get(e["method"])), f3(gt_acc.get(e["method"]))] for e in core["identification"]]
    return ("**Identificação com segmentação perfeita, medida por tempo** (acerto ponderado: tempo de música anotada rotulado certo ÷ tempo de música anotada; "
            "`frame_accuracy`: grade de 1 s contra o GT inteiro, onde o tempo sem música anotada conta como silêncio e só acerta se nenhum trecho o cobre; médias dos itens)\n\n"
            + _md(["Identificador", "acerto ponderado", "`frame_accuracy`"], rows))


def md_pipeline_matrix(core: dict, ceilings: dict, gt_acc: dict[str, float]) -> str:
    """Matriz segmentador × identificador em `frame_accuracy`, com o teto `A*` e a linha das fronteiras anotadas (espelha `tex_pipeline_matrix`)."""
    ids = PIPELINE_IDENTIFIERS
    frame = {(e["seg_method"], e["id_method"]): e["mean_frame_accuracy"] for e in core["frame"]}
    segs = sorted((s for s in CEILING_SEGMENTERS if s in ceilings), key=lambda s: -frame.get((s, ids[0]), -1.0))
    rows = [[f"`{s}`", f3(ceilings[s]["a_star"][0])] + [f3(frame.get((s, i))) if (s, i) in frame else "—" for i in ids] for s in segs]
    rows.append(["**fronteiras anotadas**", "1.000"] + [f3(gt_acc.get(i)) for i in ids])
    return ("**Pipeline completo** (`frame_accuracy`, grade de 1 s contra o GT; `A*` é o teto do segmentador com classificador perfeito; "
            "a última linha dá cada identificador com segmentação perfeita; `—` = par não rodado)\n\n"
            + _md(["Segmentador", "A*"] + [f"`{i}`" for i in ids], rows))


def md_summary(core: dict, ceilings: dict) -> str:
    """Resumo do README: identificação nas fronteiras do GT e, por segmentador, F1 de fronteiras, teto e pipeline."""
    ident_rows = [[f"`{e['method']}`", f"{e['mean_segment_accuracy']:.3f}"] for e in core["identification"]]
    f1 = {e["method"]: e["mean"]["3.0s"]["f1"] for e in core["segmentation"]}
    pipe = {(e["seg_method"], e["id_method"]): e["mean_frame_accuracy"] for e in core["frame"]}
    segs = sorted({s for s, _ in pipe}, key=lambda s: -pipe.get((s, SUMMARY_IDENTIFIERS[0]), -1.0))

    def cell(v) -> str:
        return "—" if v is None else f"{v:.3f}"

    seg_rows = [[f"`{s}`", cell(f1.get(s)), cell(ceilings[s]["a_star"][0] if s in ceilings else None)]
                + [cell(pipe.get((s, i))) for i in SUMMARY_IDENTIFIERS] for s in segs]
    return ("**Identificação sobre as fronteiras do ground truth** (`segment_accuracy`; só os trechos de música anotada)\n\n"
            + _md(["Identificador", "segment_accuracy"], ident_rows)
            + "\n\n**Pipeline completo por segmentador** (`frame_accuracy`; `teto` = `A*`, o máximo que o segmentador permite com classificador perfeito)\n\n"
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
    parser.add_argument("--tex-dir", default=None, help="Pasta de saída dos .tex (ex.: ../overleaf-fdg2027/tables)")
    parser.add_argument("--readme", default=None, help="Documento de resultados (docs/results.md) cujos blocos `mirbench:paper:*` serão regravados")
    parser.add_argument("--summary", default=None, help="README cujo bloco `mirbench:paper:summary` (resumo) será regravado")
    args = parser.parse_args(argv)

    results_dir, runs_dir = Path(args.results_dir), Path(args.runs_dir)
    core = load_core(results_dir)
    ceilings = {k: v for k, v in ceiling_summary(Path(args.exp_results) / "ceiling_table.json").items() if k in CEILING_SEGMENTERS}
    has_runs = runs_dir.is_dir()
    acc = item_accuracy(results_dir)
    pipe_acc = pipeline_item_accuracy(results_dir)
    pipe_ceiling = item_ceiling(Path(args.exp_results) / "ceiling_table.json")

    tables = {
        "tab_segmentation": tex_segmentation(core),
        "tab_seg_summary": tex_seg_summary(ceilings),
        "tab_identification": tex_identification(core),
        "tab_heatmap": tex_heatmap(acc),
        "tab_heatmap_pipeline": tex_heatmap(pipe_acc, caption=pipeline_heatmap_caption(pipe_acc, bool(pipe_ceiling)), label="tab:heatmap-pipeline",
                                         order=game_order(acc), ceiling=pipe_ceiling or None) if pipe_acc else None,
        "tab_pipeline_matrix": tex_pipeline_matrix(core, ceilings, gt_boundary_frame_accuracy(runs_dir) if has_runs else None),
    }
    if args.tex_dir:
        out = Path(args.tex_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, text in tables.items():
            if text is None:
                continue
            (out / f"{name}.tex").write_text(text, encoding="utf-8")
            print(f"  {out / (name + '.tex')}")
    if args.readme:
        path = Path(args.readme)
        text = path.read_text(encoding="utf-8")
        text = replace_block(text, "ceiling", md_ceiling(ceilings))
        if "<!-- mirbench:paper:heatmap -->" in text:
            text = replace_block(text, "heatmap", md_heatmap(acc))
        gt_acc = gt_boundary_frame_accuracy(runs_dir) if has_runs else {}
        if "<!-- mirbench:paper:heatmap-pipeline -->" in text and pipe_acc:
            text = replace_block(text, "heatmap-pipeline", md_heatmap(pipe_acc, title=PIPELINE_HEATMAP_TITLE, order=game_order(acc), ceiling=pipe_ceiling or None))
        if "<!-- mirbench:paper:identification-time -->" in text:
            text = replace_block(text, "identification-time", md_identification_time(core, time_accuracy(runs_dir) if has_runs else {}, gt_acc))
        if "<!-- mirbench:paper:pipeline-matrix -->" in text:
            text = replace_block(text, "pipeline-matrix", md_pipeline_matrix(core, ceilings, gt_acc))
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
