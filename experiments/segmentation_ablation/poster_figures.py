"""Figuras (TikZ) e números (macros LaTeX) do pôster, gerados dos mesmos `results/`, `runs/` e ground truth do paper.

Cada figura sai em um `.tex` com uma `tikzpicture` em centímetros, na largura de uma coluna do pôster (`COLUMN_W`); os números do
texto saem em `numeros.tex` como `\\newcommand`, para que nada seja digitado à mão no pôster.

    python -m experiments.segmentation_ablation.poster_figures --dataset <dataset> --out ../poster-ufmg/figures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from experiments.segmentation_ablation import paper_tables as pt
from mirbench.benchmark.pipeline import NO_MUSIC, frame_labels

COLUMN_W = 25.9                        # cm, largura útil de uma coluna do pôster
SEGMENTERS = ("gated_grid", "fixed_grid", "self_similarity", "energy")   # ordem decrescente do teto A*
IDS = pt.PIPELINE_IDENTIFIERS
SHORT_GAMES = {
    "capcoms-soccer-shootout": "Capcom's Soccer", "front-mission-gun-hazard": "Front Mission",
    "legend-of-zelda-the-a-link-to-the-past": "Zelda: Link to the Past", "street-fighter-ii": "Street Fighter II",
}
HEATMAP_SHADE = 66                     # % da cor base no valor 1,000
# janela da figura da linha do tempo: 4 min de um vídeo em que os quatro segmentadores se comportam de modo bem diferente
TIMELINE_ITEM, TIMELINE_START, TIMELINE_LEN = "final-fantasy-iv", 1360, 240
TIMELINE_IDENTIFIER = "nmfp"
N_TRACK_COLORS = 10                    # `tc0`..`tc9` em poster.tex


def fmt(v, nd: int = 3) -> str:
    return "--" if v is None else f"{v:.{nd}f}".replace(".", ",")


def mfmt(v, nd: int = 3) -> str:
    """`fmt` para usar dentro de $...$: a vírgula decimal vai entre chaves para não ganhar espaço de pontuação."""
    return fmt(v, nd).replace(",", "{,}")


def head(name: str) -> str:
    """Rótulo horizontal de coluna: os nomes longos quebram em duas linhas (sem rotação, para não deixar espaço vazio)."""
    if name == "dejavu_tuned":
        return r"\texttt{dejavu\_}\\\texttt{tuned}"
    return mono(name)


def mono(name: str) -> str:
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def game(item_id: str) -> str:
    return SHORT_GAMES.get(item_id) or pt.game_name(item_id)


def fs(size: float, lead: float | None = None) -> str:
    return rf"\fontsize{{{size}pt}}{{{lead or size * 1.1:.1f}pt}}\selectfont"


def picture(body: list[str]) -> str:
    # `every node`: as figuras ficam dentro de um nó (poster.tex) com `anchor=north west,inner sep=0pt`, que os nós internos herdariam
    return "\\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={anchor=center,inner sep=0.3333em}]\n" + "\n".join(body) + "\n\\end{tikzpicture}\n"


# ── heatmaps ───────────────────────────────────────────────────────────────────

def heatmap(rows: list[tuple[str, list[float | None]]], cols: list[str], lead: list[float] | None = None, lead_label: str = r"$A^{*}$",
            name_w: float = 5.6, ch: float = 0.6, font: float = 16, head_font: float = 14, mean: bool = True) -> str:
    """Mapa de calor jogo x coluna; `lead` é uma coluna extra (teto A*) em cinza; em cada linha o maior valor vai em negrito."""
    n_cols = len(cols) + (1 if lead else 0)
    gap = 0.3 if lead else 0.0
    cw = (COLUMN_W - name_w - gap) / n_cols
    body: list[str] = []

    def cell(x: float, y: float, txt: str, fill: str, bold: bool = False) -> None:
        b = r"\bfseries " if bold else ""
        body.append(rf"\node[fill={fill},minimum width={cw - 0.07:.3f}cm,minimum height={ch - 0.07:.3f}cm,inner sep=0pt,font={fs(font)}] "
                    rf"at ({x:.3f},{y:.3f}) {{{b}{txt}}};")

    def col_x(j: int) -> float:
        return name_w + cw * (j + 0.5) + (gap if lead and j > 0 else 0.0)

    for j, label in enumerate(([lead_label] if lead else []) + [head(c) for c in cols]):
        body.append(rf"\node[anchor=south,align=center,inner sep=0pt,font={fs(head_font)}] at ({col_x(j):.3f},{ch / 2 + 0.1:.3f}) {{{label}}};")
    for i, (name, vals) in enumerate(rows):
        y = -i * ch
        body.append(rf"\node[anchor=west,inner sep=0pt,font={fs(font)}] at (0,{y:.3f}) {{{name}}};")
        shift = 0
        if lead:
            cell(col_x(0), y, fmt(lead[i]), f"black!{int(round(26 * lead[i]))}")
            shift = 1
        best = max((v for v in vals if v is not None), default=None)
        for j, v in enumerate(vals):
            cell(col_x(j + shift), y, fmt(v), "white" if v is None else f"hm!{int(round(HEATMAP_SHADE * v))}", bold=v is not None and v == best)
    if mean:
        y = -len(rows) * ch - 0.15
        body.append(rf"\draw[line width=1pt,black!60] (0,{y + ch / 2 + 0.07:.3f}) -- ({COLUMN_W:.3f},{y + ch / 2 + 0.07:.3f});")
        body.append(rf"\node[anchor=west,inner sep=0pt,font={fs(font)}\bfseries] at (0,{y:.3f}) {{Média}};")
        if lead:
            body.append(rf"\node[font={fs(font)}\bfseries] at ({col_x(0):.3f},{y:.3f}) {{{fmt(float(np.mean(lead)))}}};")
        for j in range(len(cols)):
            vals = [r[1][j] for r in rows if r[1][j] is not None]
            body.append(rf"\node[font={fs(font)}\bfseries] at ({col_x(j + (1 if lead else 0)):.3f},{y:.3f}) {{{fmt(float(np.mean(vals)))}}};")
    return picture(body)


def fig_heatmap_identification(acc: dict, order: list[str]) -> str:
    rows = [(game(g), [acc[i].get(g) for i in IDS]) for g in order]
    return heatmap(rows, list(IDS), ch=0.57, font=16.5)


def fig_heatmap_pipeline(pipe: dict, ceiling: dict, order: list[str]) -> str:
    rows = [(game(g), [pipe[i].get(g) for i in IDS]) for g in order]
    return heatmap(rows, list(IDS), lead=[ceiling[g] for g in order], name_w=6.7, ch=0.67, font=17.5, head_font=15)


def fig_pipeline_matrix(core: dict, ceilings: dict) -> str:
    """Matriz 4 x 6 (timeline accuracy), com o teto A* de cada segmentador."""
    frame = {(e["seg_method"], e["id_method"]): e["mean_frame_accuracy"] for e in core["frame"]}
    segs = sorted((s for s in SEGMENTERS if s in ceilings), key=lambda s: -frame.get((s, IDS[0]), -1.0))
    rows = [(mono(s), [frame.get((s, i)) for i in IDS]) for s in segs]
    return heatmap(rows, list(IDS), lead=[ceilings[s]["a_star"][0] for s in segs], name_w=5.9, ch=1.2, font=20, head_font=15.5, mean=False)


# ── barras e esquemas ─────────────────────────────────────────────────────────

def fig_ceiling(ceilings: dict) -> str:
    """Segmentadores x (teto A*, três perdas): uma coluna por medida, com barras na mesma escala dentro da coluna e o valor alinhado à direita.

    Os títulos das colunas fazem o papel de legenda; as perdas somam `1 - A*`. A coluna do teto usa a escala 0 a 1; as perdas, 0 a 0,25."""
    segs = sorted((s for s in SEGMENTERS if s in ceilings), key=lambda s: -ceilings[s]["a_star"][0])
    cols = [("a_star", r"Teto\\$A^{*}$", "hm!70", 1.0, 4.4), ("music_uncovered", "Música fora\\\\dos trechos", "segA", 0.25, 5.4),
            ("silence_mixing", "Silêncio e música\\\\no mesmo trecho", "segB", 0.25, 5.4), ("track_mixing", "Duas faixas\\\\no mesmo trecho", "segC", 0.25, 5.4)]
    name_w, row_h, bar_h, head_h = COLUMN_W - sum(c[4] for c in cols), 0.8, 0.46, 1.5
    body: list[str] = []
    x_left = [name_w + sum(c[4] for c in cols[:k]) for k in range(len(cols))]
    for (key, title, color, top, w), x0 in zip(cols, x_left):
        body.append(rf"\node[anchor=south,align=center,inner sep=0pt,font={fs(17, 19)}\bfseries] at ({x0 + w / 2:.3f},0.15) {{{title}}};")
    body.append(rf"\draw[line width=1pt,black!60] (0,0) -- ({COLUMN_W:.3f},0);")
    for i, s in enumerate(segs):
        y = -(i + 0.5) * row_h
        body.append(rf"\node[anchor=west,inner sep=0pt,font={fs(17)}] at (0,{y:.3f}) {{{mono(s)}}};")
        for (key, title, color, top, w), x0 in zip(cols, x_left):
            v = ceilings[s][key][0] if key == "a_star" else ceilings[s][key]
            bar_w = (w - 1.9) * v / top
            if bar_w > 0.01:
                body.append(rf"\fill[{color}] ({x0 + 0.15:.3f},{y - bar_h / 2:.3f}) rectangle ({x0 + 0.15 + bar_w:.3f},{y + bar_h / 2:.3f});")
            bold = r"\bfseries " if key == "a_star" else ""
            body.append(rf"\node[anchor=east,inner sep=0pt,font={fs(17)}] at ({x0 + w - 0.1:.3f},{y:.3f}) {{{bold}{fmt(v)}}};")
        if i < len(segs) - 1:
            body.append(rf"\draw[line width=0.5pt,black!20] (0,{-(i + 1) * row_h:.3f}) -- ({COLUMN_W:.3f},{-(i + 1) * row_h:.3f});")
    body.append(rf"\draw[line width=1pt,black!60] (0,{-len(segs) * row_h:.3f}) -- ({COLUMN_W:.3f},{-len(segs) * row_h:.3f});")
    return picture(body)


def fig_loss_split(rows: list[tuple[str, float, float]]) -> str:
    """Divisão da perda: uma barra de 0 a 1 por linha (tempo rotulado corretamente, perda na identificação, perda na segmentação).

    `rows` = (nome, acerto, teto A*). Os cabeçalhos coloridos das colunas de valores fazem o papel de legenda, como na tabela do teto."""
    name_w, bar_w, col_w, row_h = 5.0, 10.2, 3.3, 1.5
    bar_x0 = name_w + 0.1
    col_x0 = bar_x0 + bar_w + 0.5
    heads = [(r"tempo rotulado\\corretamente", "hm!66"), (r"perda na\\identificação", "idn!75"), (r"perda na\\segmentação", "seg!75")]
    body: list[str] = []
    for k, (text, color) in enumerate(heads):
        cx = col_x0 + (k + 0.5) * col_w
        body.append(rf"\node[anchor=south,align=center,inner sep=0pt,font={fs(14, 16)}\bfseries] at ({cx:.2f},0.55) {{{text}}};")
        body.append(rf"\fill[{color}] ({cx - col_w / 2 + 0.15:.2f},0.2) rectangle ({cx + col_w / 2 - 0.15:.2f},0.42);")
    body.append(rf"\draw[line width=1pt,black!60] (0,0) -- ({COLUMN_W:.2f},0);")
    for i, (name, acc, a_star) in enumerate(rows):
        y = -(i + 0.5) * row_h
        body.append(rf"\node[anchor=west,inner sep=0pt,font={fs(18)}] at (0,{y:.3f}) {{{name}}};")
        for lo, hi, fill in ((0.0, acc, "hm!66"), (acc, a_star, "idn!75"), (a_star, 1.0, "seg!75")):
            if hi - lo > 1e-9:
                body.append(rf"\fill[{fill}] ({bar_x0 + lo * bar_w:.3f},{y - 0.4:.3f}) rectangle ({bar_x0 + hi * bar_w:.3f},{y + 0.4:.3f});")
        body.append(rf"\draw[white,line width=1pt] ({bar_x0 + acc * bar_w:.3f},{y - 0.4:.3f}) -- ({bar_x0 + acc * bar_w:.3f},{y + 0.4:.3f});")
        body.append(rf"\draw[white,line width=1pt] ({bar_x0 + a_star * bar_w:.3f},{y - 0.4:.3f}) -- ({bar_x0 + a_star * bar_w:.3f},{y + 0.4:.3f});")
        for k, (value, bold) in enumerate(((fmt(acc), r"\bfseries "), (f"$-${fmt(a_star - acc)}", ""), (f"$-${fmt(1 - a_star)}", ""))):
            body.append(rf"\node[anchor=east,inner sep=0pt,font={fs(18)}] at ({col_x0 + (k + 1) * col_w - 0.25:.2f},{y:.3f}) {{{bold}{value}}};")
        if i < len(rows) - 1:
            body.append(rf"\draw[line width=0.5pt,black!20] (0,{-(i + 1) * row_h:.3f}) -- ({COLUMN_W:.2f},{-(i + 1) * row_h:.3f});")
    yb = -len(rows) * row_h
    body.append(rf"\draw[line width=1pt,black!60] (0,{yb:.3f}) -- ({COLUMN_W:.2f},{yb:.3f});")
    body.append(rf"\node[anchor=north,inner sep=1pt,font={fs(15)}] at ({bar_x0:.2f},{yb - 0.05:.2f}) {{0}};")
    body.append(rf"\node[anchor=north,inner sep=1pt,font={fs(15)}] at ({bar_x0 + bar_w:.2f},{yb - 0.05:.2f}) {{1}};")
    return picture(body)


def loss_split_rows(core: dict, ceilings: dict, per_game: dict[str, float], ceiling_by_game: dict[str, float]) -> list[tuple[str, float, float]]:
    """Média dos jogos do melhor pipeline e os dois jogos em que a perda é dominada pela segmentação e pela identificação."""
    best = max(core["frame"], key=lambda e: e["mean_frame_accuracy"])
    seg_game, id_game = loss_games(per_game, ceiling_by_game)
    return [("Média dos jogos", best["mean_frame_accuracy"], ceilings[best["seg_method"]]["a_star"][0]),
            (game(seg_game), per_game[seg_game], ceiling_by_game[seg_game]), (game(id_game), per_game[id_game], ceiling_by_game[id_game])]


def loss_games(per_game: dict[str, float], ceiling_by_game: dict[str, float]) -> tuple[str, str]:
    """Jogos em que o melhor pipeline mais perde na segmentação (1 - A*) e na identificação (A* - medida): a divisão da perda muda de jogo para jogo."""
    seg = max(per_game, key=lambda g: 1 - ceiling_by_game[g])
    ident = max(per_game, key=lambda g: ceiling_by_game[g] - per_game[g])
    return seg, ident


def fig_pipeline_diagram() -> str:
    """Vídeo -> segmentador -> identificador -> linha do tempo, com o catálogo de faixas entrando no identificador.

    Entre as etapas aparece a perda (setas vermelhas), e o ground truth (anotação manual) é a régua usada nos pontos em que ela é medida.
    A saída são trechos, cada um com uma faixa do catálogo; a medida segundo a segundo só serve para pontuá-la."""
    w, h, pitch = 5.4, 3.0, 6.8
    xs = [w / 2 + i * pitch for i in range(4)]
    cards = [("Vídeo", "black!8", r"áudio com música,\\efeitos e diálogos", None),
             ("Segmentador", "seg!22", r"intervalos de tempo\\sem rótulo", "4 métodos"),
             ("Identificador", "idn!22", r"uma faixa do\\catálogo por trecho", "6 métodos"),
             ("Linha do tempo", "black!8", r"trechos, cada um\\com uma faixa", None)]
    body: list[str] = []
    for i, ((title, fill, sub, count), x) in enumerate(zip(cards, xs)):
        body.append(rf"\node[draw=ink,fill={fill},rounded corners=3mm,line width=1.1pt,minimum width={w}cm,minimum height={h}cm,inner sep=0pt] (n{i}) at ({x:.2f},0) {{}};")
        body.append(rf"\node[anchor=north,align=center,inner sep=0pt,font={fs(19)}\bfseries] at ({x:.2f},{h / 2 - 0.3:.2f}) {{{title}}};")
        text = sub + (r"\\\textbf{" + count + "}" if count else "")
        body.append(rf"\node[anchor=north,text width={w - 0.5}cm,align=center,inner sep=0pt,font={fs(15.5, 18)}] at ({x:.2f},{h / 2 - 1.2:.2f}) {{{text}}};")
    for i in range(3):
        body.append(rf"\draw[-{{Stealth[length=4.5mm,width=4mm]}},line width=2pt,ink] (n{i}.east) -- (n{i + 1}.west);")
    body.append(rf"\node[draw=ink,fill=white,rounded corners=3mm,line width=1.1pt,minimum width={w + 1.4}cm,minimum height=1.2cm,align=center,"
                rf"font={fs(19)}] (cat) at ({xs[2]:.2f},{h / 2 + 1.5:.2f}) {{catálogo de faixas\\limpas da trilha}};")
    body.append(r"\draw[-{Stealth[length=4.5mm,width=4mm]},line width=2pt,ink] (cat.south) -- (n2.north);")
    gt_y = -h / 2 - 3.9
    body.append(rf"\node[draw=ink!70,fill=tc4!45,rounded corners=2mm,line width=1pt,minimum width={COLUMN_W - 0.5}cm,minimum height=1.1cm,font={fs(18)}] "
                rf"(gt) at ({COLUMN_W / 2:.2f},{gt_y:.2f}) {{\textbf{{Ground truth}}: anotação manual da trilha de cada vídeo}};")
    losses = [r"\textbf{perda na}\\\textbf{segmentação}", r"\textbf{perda na}\\\textbf{identificação}"]
    for k, name in enumerate(losses):
        xg = (xs[k + 1] + xs[k + 2]) / 2
        body.append(rf"\draw[-{{Stealth[length=3.5mm,width=3mm]}},line width=2pt,ufmgred] ({xg:.2f},0) -- ({xg:.2f},{-h / 2 - 0.45:.2f});")
        body.append(rf"\node[anchor=north,draw=ufmgred,fill=white,rounded corners=2mm,line width=1pt,text=ufmgred,align=center,inner sep=3pt,font={fs(16, 19)}] "
                    rf"(L{k}) at ({xg:.2f},{-h / 2 - 0.5:.2f}) {{{name}}};")
        body.append(rf"\draw[-{{Stealth[length=3.5mm,width=3mm]}},dashed,line width=1.5pt,ink!70] ({xg:.2f},{gt_y + 0.55:.2f}) -- (L{k}.south);")
    body.append(rf"\draw[-{{Stealth[length=3.5mm,width=3mm]}},dashed,line width=1.5pt,ink!70] ({xs[3]:.2f},{gt_y + 0.55:.2f}) -- (n3.south);")
    body.append(rf"\node[anchor=west,align=left,inner sep=0pt,font={fs(15.5, 18)}] at ({xs[3] + 0.25:.2f},{-h / 2 - 1.5:.2f}) {{acerto total\\por segundo}};")
    return picture(body)


# Exemplo de 12 s usado nas três figuras da metodologia: a referência tem três faixas (A, B, C) e 2 s sem música ("—"); o segmentador devolve
# três trechos (o último não cobre o segundo 11) e o identificador erra o terceiro (D em vez de C).
EXAMPLE_GT = [(0, 4, "A"), (4, 6, "—"), (6, 9, "B"), (9, 12, "C")]
EXAMPLE_SEGS = [(0, 5), (5, 10), (10, 11)]
EXAMPLE_IDENT = ["A", "B", "D"]
TRACK_COLOR = {"A": "tc0", "B": "tc3", "C": "tc2", "D": "red!45", "—": "black!10"}
OUTCOME_STYLE = {"ok": ("green!30", r"$\checkmark$"), "nao_coberta": ("segA", r"$\times$"), "silencio_musica": ("segB", r"$\times$"),
                 "duas_faixas": ("segC", r"$\times$"), "identificacao": ("red!45", r"$\times$")}


def _oracle_labels() -> list[str]:
    """Rótulo do classificador perfeito em cada trecho previsto: a faixa (ou "—") que ocupa mais tempo dentro dele."""
    out = []
    for a, b in EXAMPLE_SEGS:
        dur: dict[str, float] = {}
        for ga, gb, label in EXAMPLE_GT:
            overlap = min(b, gb) - max(a, ga)
            if overlap > 0:
                dur[label] = dur.get(label, 0.0) + overlap
        out.append(max(sorted(dur), key=dur.get))
    return out


def _classify(x: float, y: float, oracle: list[str]) -> str:
    """Causa da perda (ou `ok`) no intervalo [x, y) do exemplo.

    `nao_coberta`: música fora de todo trecho; `silencio_musica` e `duas_faixas`: o trecho mistura música com tempo sem música, ou duas faixas, e o
    rótulo único erra o intervalo, qualquer que seja o rótulo (perda da segmentação); `identificacao`: o classificador perfeito acertaria, o
    identificador errou."""
    mid = (x + y) / 2
    gt = next(label for a, b, label in EXAMPLE_GT if a <= mid < b)
    seg = next((s for s, (a, b) in enumerate(EXAMPLE_SEGS) if a <= mid < b), None)
    if seg is None:
        return "ok" if gt == "—" else "nao_coberta"
    if oracle[seg] != gt:
        return "silencio_musica" if "—" in (gt, oracle[seg]) else "duas_faixas"
    return "ok" if EXAMPLE_IDENT[seg] == gt else "identificacao"


def example_outcomes() -> tuple[list[str], list[str]]:
    """Rótulos do classificador perfeito e o resultado de cada segundo do exemplo (a discretização em 1 s, usada só na métrica)."""
    oracle = _oracle_labels()
    return oracle, [_classify(k, k + 1, oracle) for k in range(12)]


def example_intervals() -> list[tuple[float, float, str]]:
    """Os mesmos resultados como intervalos contínuos: erros contíguos formam um só intervalo, sem fronteiras de 1 s."""
    oracle = _oracle_labels()
    cuts = sorted({0.0, 12.0} | {float(v) for a, b, _ in EXAMPLE_GT for v in (a, b)} | {float(v) for a, b in EXAMPLE_SEGS for v in (a, b)})
    out: list[tuple[float, float, str]] = []
    for x, y in zip(cuts, cuts[1:]):
        cls = _classify(x, y, oracle)
        if out and out[-1][2] == cls:
            out[-1] = (out[-1][0], y, cls)
        else:
            out.append((x, y, cls))
    return out


def _example_geometry() -> tuple[float, float]:
    label_w = 5.9
    return label_w, (COLUMN_W - label_w - 0.3) / 12


def _example_row(body: list[str], y: float, title: str, items: list[tuple], h: float = 0.8) -> None:
    label_w, u = _example_geometry()
    body.append(rf"\node[anchor=east,align=right,inner sep=0pt,font={fs(16, 17.5)}] at ({label_w - 0.3:.2f},{y:.2f}) {{{title}}};")
    for a, b, txt, fill in items:
        body.append(rf"\draw[fill={fill},draw=ink!70,line width=0.8pt] ({label_w + a * u:.3f},{y - h / 2:.3f}) rectangle ({label_w + b * u:.3f},{y + h / 2:.3f});")
        body.append(rf"\node[font={fs(15 if len(txt) > 8 else 18)}] at ({label_w + (a + b) * u / 2:.3f},{y:.3f}) {{{txt}}};")


def _example_strip(body: list[str], y: float, title: str, cells: list[tuple[str, str]], h: float = 0.8) -> None:
    label_w, u = _example_geometry()
    body.append(rf"\node[anchor=east,align=right,inner sep=0pt,font={fs(16, 17.5)}] at ({label_w - 0.3:.2f},{y:.2f}) {{{title}}};")
    for k, (fill, symbol) in enumerate(cells):
        body.append(rf"\draw[fill={fill},draw=ink!70,line width=0.8pt] ({label_w + k * u:.3f},{y - h / 2:.3f}) rectangle ({label_w + (k + 1) * u:.3f},{y + h / 2:.3f});")
        body.append(rf"\node[font={fs(18)}] at ({label_w + (k + 0.5) * u:.3f},{y:.3f}) {{{symbol}}};")


def _example_axis(body: list[str], y: float) -> None:
    label_w, u = _example_geometry()
    body.append(rf"\draw[->,line width=0.8pt] ({label_w:.2f},{y:.2f}) -- ({label_w + 12 * u + 0.3:.2f},{y:.2f});")
    for k in range(0, 13, 2):
        body.append(rf"\draw[line width=0.8pt] ({label_w + k * u:.3f},{y:.2f}) -- ({label_w + k * u:.3f},{y - 0.15:.2f});")
        body.append(rf"\node[anchor=north,inner sep=1pt,font={fs(15)}] at ({label_w + k * u:.3f},{y - 0.15:.2f}) {{{k}}};")
    body.append(rf"\node[anchor=north west,inner sep=0pt,font={fs(15)}] at ({label_w + 12 * u + 0.2:.2f},{y + 0.05:.2f}) {{s}};")


def _reference_items() -> list[tuple]:
    return [(a, b, "sem música" if label == "—" else label, TRACK_COLOR[label]) for a, b, label in EXAMPLE_GT]


def _example_interval_row(body: list[str], y: float, title: str, items: list[tuple], h: float = 0.8) -> None:
    """Linha de intervalos contínuos: `items` = (início, fim, texto, preenchimento, borda)."""
    label_w, u = _example_geometry()
    body.append(rf"\node[anchor=east,align=right,inner sep=0pt,font={fs(16, 17.5)}] at ({label_w - 0.3:.2f},{y:.2f}) {{{title}}};")
    for a, b, txt, fill, draw in items:
        body.append(rf"\draw[fill={fill},draw={draw},line width=0.8pt] ({label_w + a * u:.3f},{y - h / 2:.3f}) rectangle ({label_w + b * u:.3f},{y + h / 2:.3f});")
        if txt:
            body.append(rf"\node[font={fs(17)}\bfseries,text=ink!80] at ({label_w + (a + b) * u / 2:.3f},{y:.3f}) {{{txt}}};")


def _example_legend(body: list[str], y: float, items: list[tuple[str, str, str]], title: str = "") -> None:
    """Legenda numa linha própria: `items` = (preenchimento, borda, nome)."""
    label_w, _ = _example_geometry()
    if title:
        body.append(rf"\node[anchor=east,inner sep=0pt,font={fs(15)}] at ({label_w - 0.3:.2f},{y:.2f}) {{{title}}};")
    x = label_w
    for fill, draw, name in items:
        body.append(rf"\draw[fill={fill},draw={draw},line width=0.8pt] ({x:.2f},{y - 0.27:.2f}) rectangle ({x + 0.5:.2f},{y + 0.27:.2f});")
        body.append(rf"\node[anchor=west,inner sep=0pt,font={fs(15)}] at ({x + 0.7:.2f},{y:.2f}) {{{name}}};")
        x += 1.5 + 0.25 * len(name)


def fig_example_pipeline() -> str:
    """O pipeline em um exemplo de 12 s: ground truth e segmentação; perda na segmentação; resposta do identificador; acerto total por segundo.

    Os passos 2 e 3 trabalham com intervalos contínuos e não contam nada: no 2 aparecem só as perdas da segmentação (o resto fica em branco,
    tracejado, pois depende da classificação) e no 3 o identificador preenche esse resto com as faixas que respondeu (a errada em vermelho).
    A discretização em 1 s e as contas só aparecem no passo 4, que é a métrica."""
    label_w, u = _example_geometry()
    _, outcome = example_outcomes()
    n_ok, n_a_star = outcome.count("ok"), outcome.count("ok") + outcome.count("identificacao")
    seg_loss = {"nao_coberta", "silencio_musica", "duas_faixas"}
    intervals = example_intervals()
    body: list[str] = []

    def step(y: float, number: int, color: str, title: str) -> None:
        body.append(rf"\node[circle,fill={color},text=white,minimum size=0.62cm,inner sep=0pt,font={fs(14)}\bfseries] at (0.3,{y:.2f}) {{{number}}};")
        body.append(rf"\node[anchor=west,inner sep=0pt,font={fs(17)}\bfseries] at (0.8,{y:.2f}) {{{title}}};")

    def eq(y: float, text: str, color: str = "ink") -> None:
        body.append(rf"\node[anchor=west,inner sep=0pt,text={color},font={fs(18)}\bfseries] at ({label_w:.2f},{y:.2f}) {{{text}}};")

    def answer_at(a: float, b: float) -> str:
        mid = (a + b) / 2
        return next(EXAMPLE_IDENT[s] for s, (sa, sb) in enumerate(EXAMPLE_SEGS) if sa <= mid < sb)

    step(0.0, 1, "ink", "Ground truth e segmentação")
    _example_row(body, -1.0, "Ground truth", _reference_items())
    _example_row(body, -2.1, "Segmentação", [(a, b, rf"$S_{{{s + 1}}}$", "white") for s, (a, b) in enumerate(EXAMPLE_SEGS)])

    step(-3.5, 2, "seg", "Perda na segmentação: intervalos em que o trecho erra, seja qual for o rótulo")
    hold = ("white", "black!35,dashed")
    items = [(a, b, "", OUTCOME_STYLE[cls][0], "ink!70") if cls in seg_loss else (a, b, "", *hold) for a, b, cls in intervals]
    _example_interval_row(body, -4.6, r"Perda da\\segmentação", items)
    _example_legend(body, -5.75, [(OUTCOME_STYLE[k][0], "ink!70", n) for k, n in (("nao_coberta", "fora dos trechos"), ("silencio_musica", "silêncio e música"),
                                                                                  ("duas_faixas", "duas faixas"))] + [(hold[0], hold[1], "em espera")],
                    "tipos de perda:")

    step(-7.2, 3, "idn", "Resposta do identificador: preenche o que a segmentação deixou e pode errar")
    items = []
    for a, b, cls in intervals:
        if cls in seg_loss:
            items.append((a, b, "", OUTCOME_STYLE[cls][0], "ink!70"))
        else:
            label = answer_at(a, b)
            items.append((a, b, label, TRACK_COLOR[label], "ink!70"))
    _example_interval_row(body, -8.3, r"Resposta do\\identificador", items)
    _example_legend(body, -9.45, [(OUTCOME_STYLE["silencio_musica"][0], "ink!70", "perda da segmentação"), ("red!45", "ink!70", "resposta errada")])

    step(-11.0, 4, "ufmgred", "Acerto total: só aqui o tempo é discretizado, em segundos")
    cell_w = u
    for k in range(13):                                                              # tracejado nos cortes de 1 s, das células até a resposta
        x = label_w + k * cell_w
        body.append(rf"\draw[dashed,line width=0.7pt,black!45] ({x:.3f},-14.2) -- ({x:.3f},-13.65);")
    _example_row(body, -12.0, "Ground truth", _reference_items())
    answer = [(a, b, label, TRACK_COLOR[label]) for (a, b), label in zip(EXAMPLE_SEGS, EXAMPLE_IDENT)]
    covered_end = max(b for _, b in EXAMPLE_SEGS)
    answer.append((covered_end, 12, "", "black!10"))
    _example_row(body, -13.25, r"Resposta do\\pipeline", answer)
    _example_strip(body, -14.6, "Acerto total", [OUTCOME_STYLE[o] for o in outcome])
    _example_axis(body, -15.25)
    eq(-16.65, rf"acerto total $=\frac{{{n_ok}}}{{12}}\approx {fmt(n_ok / 12, 2).replace(',', '{,}')}$ (segundos certos $\div$ segundos)", "ink")
    eq(-17.7, rf"perda na segmentação $=1-A^{{*}}=1-\frac{{{n_a_star}}}{{12}}=\frac{{{12 - n_a_star}}}{{12}}$", "seg!60!black")
    eq(-18.75, rf"perda na identificação $=A^{{*}}-\mathrm{{acerto\ total}}=\frac{{{n_a_star}}}{{12}}-\frac{{{n_ok}}}{{12}}=\frac{{{n_a_star - n_ok}}}{{12}}$", "idn!70!black")
    body.append(rf"\node[anchor=west,inner sep=0pt,text=black!60,font={fs(15)}] at ({label_w:.2f},-19.7) {{$A^{{*}}$: acerto total se o identificador fosse perfeito}};")
    return picture(body)


# ── linha do tempo de um vídeo real ───────────────────────────────────────────

def timeline_data(dataset: Path, runs: Path) -> dict:
    gt = json.loads((dataset / "items" / TIMELINE_ITEM / "ground_truth.json").read_text(encoding="utf-8"))["segments"]
    gt_iv = [(g["start_time"], g["end_time"], g["file"]) for g in gt]
    out = {"gt": gt_iv, "segs": {}}
    limit = None
    for s in SEGMENTERS:
        item = json.loads((runs / f"{s}_{TIMELINE_IDENTIFIER}.json").read_text(encoding="utf-8"))["items"][TIMELINE_ITEM]
        limit = item["effective_limit_sec"]
        out["segs"][s] = [(p["start_time"], p["end_time"], p["pred"]) for p in item["segments"]]
    out["limit"] = limit
    return out


def fig_timeline(data: dict) -> str:
    start, length = TIMELINE_START, TIMELINE_LEN
    end = start + length
    label_w = 5.6
    u = (COLUMN_W - label_w - 0.2) / length
    colors: dict[str, str] = {}

    def color(label: str) -> str:
        if label == NO_MUSIC:
            return "black!10"
        if label not in colors:
            colors[label] = f"tc{len(colors) % N_TRACK_COLORS}"
        return colors[label]

    gt_labels = frame_labels(data["gt"], 1.0, data["limit"])
    body: list[str] = []

    def bars(y: float, h: float, ivs: list[tuple]) -> None:
        for a, b, lab in ivs:
            a, b = max(a, start), min(b, end)
            if b <= a:
                continue
            body.append(rf"\draw[fill={color(lab)},draw=white,line width=0.5pt] ({label_w + (a - start) * u:.3f},{y - h / 2:.3f}) "
                        rf"rectangle ({label_w + (b - start) * u:.3f},{y + h / 2:.3f});")

    ref_y = 0.0
    body.append(rf"\node[anchor=east,inner sep=0pt,font={fs(21)}] at ({label_w - 0.25:.2f},{ref_y:.2f}) {{Referência}};")
    bars(ref_y, 1.0, [(a, b, lab) for a, b, lab in data["gt"]])
    for idx, s in enumerate(SEGMENTERS):
        y = -1.4 - idx * 1.65
        pred_labels = frame_labels(data["segs"][s], 1.0, data["limit"])
        window = list(zip(gt_labels[start:end], pred_labels[start:end]))
        share = sum(1 for a, b in window if a == b) / len(window)
        body.append(rf"\node[anchor=east,inner sep=0pt,font={fs(16.5)}] at ({label_w - 0.25:.2f},{y + 0.1:.2f}) {{{mono(s)}}};")
        body.append(rf"\node[anchor=east,inner sep=0pt,font={fs(15)}] at ({label_w - 0.25:.2f},{y - 0.5:.2f}) {{{int(round(100 * share))}\% certo}};")
        bars(y + 0.1, 0.78, data["segs"][s])
        run_start, state = 0, None
        for k, (a, b) in enumerate(window + [(None, object())]):
            cur = (a == b) if a is not None else None
            if cur != state:
                if state is not None:
                    body.append(rf"\fill[{'green!45' if state else 'red!45'}] ({label_w + run_start * u:.3f},{y - 0.58:.3f}) rectangle ({label_w + k * u:.3f},{y - 0.36:.3f});")
                run_start, state = k, cur
    y_axis = -1.4 - len(SEGMENTERS) * 1.65 + 0.8
    body.append(rf"\draw[->,line width=0.8pt] ({label_w:.2f},{y_axis:.2f}) -- ({COLUMN_W - 0.1:.2f},{y_axis:.2f});")
    for t in range(0, length + 1, 60):
        body.append(rf"\draw[line width=0.8pt] ({label_w + t * u:.3f},{y_axis:.2f}) -- ({label_w + t * u:.3f},{y_axis - 0.18:.2f});")
        body.append(rf"\node[anchor=north,inner sep=1pt,font={fs(18)}] at ({label_w + t * u:.3f},{y_axis - 0.18:.2f}) {{{(start + t) // 60}:{(start + t) % 60:02d}}};")
    return picture(body)


# ── números do texto ──────────────────────────────────────────────────────────

def numbers(core: dict, ceilings: dict, stats: dict, per_game: dict[str, float] | None = None, ceiling_by_game: dict[str, float] | None = None) -> str:
    ident = {e["method"]: e["mean_segment_accuracy"] for e in core["identification"]}
    best = max(core["frame"], key=lambda e: e["mean_frame_accuracy"])
    a_star = ceilings[best["seg_method"]]["a_star"][0]
    acc = best["mean_frame_accuracy"]
    macros = {
        "NJogos": str(stats["n_items"]), "NTrechos": str(stats["n_segments"]), "NHoras": fmt(stats["hours_evaluated"], 1),
        "PctSemMusica": str(int(round(100 * stats["unannotated_share_mean"]))),
        "MedianaTrecho": str(int(round(stats["segment_sec_median"]))),
        "SegNmfp": str(int(round(100 * ident["nmfp"]))), "SegDejavuTuned": str(int(round(100 * ident["dejavu_tuned"]))),
        "SegDejavu": str(int(round(100 * ident["dejavu"]))), "SegChroma": str(int(round(100 * ident["chroma"]))),
        "SegEncodec": str(int(round(100 * ident["encodec"]))), "SegImagebind": str(int(round(100 * ident["imagebind"]))),
        "MelhorPipeline": fmt(acc), "MelhorTeto": fmt(a_star), "PerdaSegmentador": fmt(1 - a_star), "PerdaClassificador": fmt(a_star - acc), "PerdaTotal": fmt(1 - acc),
        "MelhorSeg": pt.tt(best["seg_method"]), "MelhorId": pt.tt(best["id_method"]),
    }
    _, outcome = example_outcomes()
    macros["ExemploCertos"] = str(outcome.count("ok"))
    macros["ExemploMedida"] = fmt(outcome.count("ok") / 12, 2)
    if "energy" in ceilings:
        macros["EnergyPerda"] = fmt(1 - ceilings["energy"]["a_star"][0])
        macros["EnergyMisturaFaixas"] = fmt(ceilings["energy"]["track_mixing"])
    f1 = {e["method"]: e["mean"]["3.0s"]["f1"] for e in core.get("segmentation", [])}
    if "energy" in f1:
        macros["FronteirasEnergy"] = fmt(f1["energy"])        # F1 de fronteiras (sem dígito no nome: macros LaTeX só têm letras)
    if per_game:
        worst, top = min(per_game, key=per_game.get), max(per_game, key=per_game.get)
        macros.update({"PiorJogo": game(worst), "PiorJogoValor": fmt(per_game[worst]), "MelhorJogo": game(top), "MelhorJogoValor": fmt(per_game[top])})
        if ceiling_by_game:
            seg_game, id_game = loss_games(per_game, ceiling_by_game)
            macros.update({"JogoSegNome": game(seg_game), "JogoIdNome": game(id_game)})
    return "% gerado por poster_figures.py; não editar\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="poster_figures")
    parser.add_argument("--results-dir", default=str(pt.REPO / "results"))
    parser.add_argument("--exp-results", default=str(pt.EXP_RESULTS))
    parser.add_argument("--runs-dir", default=str(pt.REPO / "runs"))
    parser.add_argument("--dataset", required=True, help="Pasta do dataset (com items/<id>/ground_truth.json)")
    parser.add_argument("--out", default=str(pt.REPO.parent / "poster-ufmg" / "figures"))
    args = parser.parse_args(argv)

    results_dir, out = Path(args.results_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    core = pt.load_core(results_dir)
    ceilings = {k: v for k, v in pt.ceiling_summary(Path(args.exp_results) / "ceiling_table.json").items() if k in pt.CEILING_SEGMENTERS}
    acc = pt.item_accuracy(results_dir)
    pipe = pt.pipeline_item_accuracy(results_dir)
    order = pt.game_order(acc)
    ceiling_by_game = pt.item_ceiling(Path(args.exp_results) / "ceiling_table.json")
    stats = json.loads((Path(args.exp_results) / "dataset_stats.json").read_text(encoding="utf-8"))["summary"]

    per_game = pipe[max(core["frame"], key=lambda e: e["mean_frame_accuracy"])["id_method"]]
    figures = {
        "fig_pipeline": fig_pipeline_diagram(),
        "fig_exemplo_pipeline": fig_example_pipeline(),
        "fig_teto": fig_ceiling(ceilings),
        "fig_perdas": fig_loss_split(loss_split_rows(core, ceilings, per_game, ceiling_by_game)),
        "fig_heatmap_identificacao": fig_heatmap_identification(acc, order),
        "fig_matriz_pipeline": fig_pipeline_matrix(core, ceilings),
        "fig_heatmap_pipeline": fig_heatmap_pipeline(pipe, ceiling_by_game, order),
        "fig_linha_do_tempo": fig_timeline(timeline_data(Path(args.dataset), Path(args.runs_dir))),
        "numeros": numbers(core, ceilings, stats, per_game=per_game, ceiling_by_game=ceiling_by_game),
    }
    for name, text in figures.items():
        (out / f"{name}.tex").write_text(text, encoding="utf-8")
        print(f"  {out / (name + '.tex')}")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    return 0


if __name__ == "__main__":
    sys.exit(main())
