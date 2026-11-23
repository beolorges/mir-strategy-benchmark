"""Testes do gerador das figuras e números do pôster (`poster_figures.py`)."""
from __future__ import annotations

import json

from experiments.segmentation_ablation import poster_figures as pf


def test_fmt_uses_decimal_comma_and_mfmt_protects_it_inside_math():
    assert pf.fmt(0.8112) == "0,811" and pf.fmt(None) == "--" and pf.fmt(9.063, 1) == "9,1"
    assert pf.mfmt(0.067) == "0{,}067"


def test_picture_resets_the_node_anchor_inherited_from_the_poster_box():
    tex = pf.picture([r"\node at (0,0) {x};"])
    assert "every node/.style={anchor=center,inner sep=0.3333em}" in tex and tex.startswith("\\begin{tikzpicture}")


def test_heatmap_shades_by_value_bolds_the_best_per_row_and_adds_the_mean_row():
    tex = pf.heatmap([("Doom", [0.9, 0.5]), ("Zelda", [0.2, 0.4])], ["nmfp", "dejavu"])
    assert r"\bfseries 0,900" in tex and r"\bfseries 0,400" in tex and r"\bfseries 0,500" not in tex.replace("Média", "")[:tex.index("Média")]
    assert "fill=hm!59" in tex                                   # 0,9 x 66
    assert tex.count("Média") == 1 and "0,550" in tex and "0,450" in tex
    assert r"\texttt{nmfp}" in tex and "Doom" in tex


def test_heatmap_with_ceiling_column_has_the_gray_cells_and_the_header():
    tex = pf.heatmap([("Doom", [0.9])], ["nmfp"], lead=[0.95])
    assert "$A^{*}$" in tex and "fill=black!25" in tex and "0,950" in tex


def test_loss_split_has_the_mean_and_the_games_where_each_stage_loses_most():
    core = {"frame": [{"seg_method": "gated_grid", "id_method": "nmfp", "mean_frame_accuracy": 0.8},
                      {"seg_method": "fixed_grid", "id_method": "nmfp", "mean_frame_accuracy": 0.7}]}
    ceilings = {"gated_grid": {"a_star": (0.95, 0.9, 1.0)}, "fixed_grid": {"a_star": (0.9, 0.8, 1.0)}}
    per_game = {"doom": 0.97, "super-mario-kart": 0.8, "clock-tower": 0.5}
    ceiling_by_game = {"doom": 0.99, "super-mario-kart": 0.85, "clock-tower": 0.97}
    assert pf.loss_games(per_game, ceiling_by_game) == ("super-mario-kart", "clock-tower")      # maior 1 - A* e maior A* - medida
    rows = pf.loss_split_rows(core, ceilings, per_game, ceiling_by_game)
    assert [r[0] for r in rows] == ["Média dos jogos", "Super Mario Kart", "Clock Tower"] and rows[0][1:] == (0.8, 0.95)
    tex = pf.fig_loss_split(rows)
    assert "0,800" in tex and "$-$0,150" in tex and "$-$0,050" in tex and "$-$0,470" in tex           # acerto e as duas perdas, por linha
    assert "perda na" in tex and "fill=" not in tex.split("\n")[0] and tex.count("\\fill[idn!75]") >= 3


def test_pipeline_diagram_shows_the_catalog_the_losses_and_the_ground_truth():
    tex = pf.fig_pipeline_diagram()
    for piece in ("Vídeo", "Segmentador", "Identificador", "Linha do tempo", "catálogo de faixas", "Ground truth", "4 métodos", "6 métodos",
                  "perda na", "segmentação", "identificação", "acerto total"):
        assert piece in tex, piece
    assert tex.count("dashed") == 3 and tex.count("ufmgred") >= 4                      # 3 setas tracejadas do ground truth; setas e rótulos de perda em vermelho


def test_ceiling_chart_has_one_aligned_column_per_measure_sorted_by_the_ceiling():
    ceilings = {"fixed_grid": {"a_star": (0.909, 0, 1), "music_uncovered": 0.0, "silence_mixing": 0.052, "track_mixing": 0.039},
                "gated_grid": {"a_star": (0.933, 0, 1), "music_uncovered": 0.007, "silence_mixing": 0.03, "track_mixing": 0.031}}
    tex = pf.fig_ceiling(ceilings)
    assert tex.index(r"\texttt{gated\_grid}") < tex.index(r"\texttt{fixed\_grid}")           # ordem decrescente do teto
    assert tex.count("anchor=east") == 8                                                        # 4 valores por segmentador, alinhados à direita da coluna
    assert "0,933" in tex and "0,052" in tex and "Duas faixas" in tex and "fill=" not in tex.split("\n")[0]
    assert "\\fill[hm!70]" in tex and "\\fill[segA]" in tex and "\\fill[segC]" in tex          # teto em azul; as três perdas de segmentação em três tons


def test_example_outcomes_split_the_twelve_seconds_by_cause():
    oracle, outcome = pf.example_outcomes()
    assert oracle == ["A", "B", "C"]                                                       # o que toca mais tempo em cada trecho
    assert [outcome.count(k) for k in ("ok", "nao_coberta", "silencio_musica", "duas_faixas", "identificacao")] == [7, 1, 2, 1, 1]


def test_example_intervals_are_contiguous_and_not_cut_at_one_second():
    intervals = pf.example_intervals()
    assert intervals == [(0.0, 4.0, "ok"), (4.0, 6.0, "silencio_musica"), (6.0, 9.0, "ok"), (9.0, 10.0, "duas_faixas"),
                         (10.0, 11.0, "identificacao"), (11.0, 12.0, "nao_coberta")]       # o erro silêncio-música é UM intervalo de 2 s


def test_example_figure_only_counts_after_the_one_second_discretization():
    tex = pf.fig_example_pipeline()
    cut = tex.index("Acerto total: só aqui")
    before, after = tex[:cut], tex[cut:]
    assert "\\frac" not in before and "\\checkmark" not in before and "\\times" not in before      # passos 2 e 3: sem contas nem células de 1 s
    assert "em espera" in before and "red!45" in before                                             # o resto fica em espera; a resposta errada (D) em vermelho
    assert "fill=idn!70" not in tex and "fill[idn!70]" not in tex and "Erro da" not in tex           # o erro do identificador não ganha cor/linha própria nas figuras
    assert after.count("dashed,line width=0.7pt") == 13                                              # um tracejado em cada corte de 1 s (0 a 12)
    assert "text=idn!70!black" in after                                                             # só a conta da perda na identificação usa a cor do identificador
    assert tex.count("Ground truth") >= 2 and "Resposta do\\\\pipeline" in after and "dashed" in after   # passo 4 remonta o GT e a resposta, com tracejado até as células
    assert "=1-\\frac{8}{12}=\\frac{4}{12}" in after and "\\frac{8}{12}-\\frac{7}{12}=\\frac{1}{12}" in after and "\\approx 0{,}58" in after
    assert "medida" not in tex
    seg_step = before[before.index("Perda na segmentação"):before.index("Resposta do identificador")]
    assert "green!30" not in seg_step and "em espera" not in seg_step.split("tipos de perda")[0]    # só perdas; sem texto nos blocos em espera


def test_numbers_come_from_the_results_not_from_the_text():
    core = {"identification": [{"method": "nmfp", "mean_segment_accuracy": 0.93}, {"method": "dejavu_tuned", "mean_segment_accuracy": 0.804},
                               {"method": "dejavu", "mean_segment_accuracy": 0.787}, {"method": "chroma", "mean_segment_accuracy": 0.686},
                               {"method": "encodec", "mean_segment_accuracy": 0.493}, {"method": "imagebind", "mean_segment_accuracy": 0.362}],
            "frame": [{"seg_method": "gated_grid", "id_method": "nmfp", "mean_frame_accuracy": 0.811}]}
    ceilings = {"gated_grid": {"a_star": (0.933, 0.9, 0.95)}}
    stats = {"n_items": 19, "n_segments": 774, "hours_evaluated": 9.0636, "unannotated_share_mean": 0.122, "segment_sec_median": 16.9}
    out = pf.numbers(core, ceilings, stats)
    for macro in (r"\NJogos}{19}", r"\NTrechos}{774}", r"\NHoras}{9,1}", r"\PctSemMusica}{12}", r"\SegNmfp}{93}", r"\SegDejavu}{79}",
                  r"\MelhorPipeline}{0,811}", r"\PerdaSegmentador}{0,067}", r"\PerdaClassificador}{0,122}", r"\ExemploCertos}{7}", r"\ExemploMedida}{0,58}"):
        assert macro in out, macro


def test_numbers_include_best_and_worst_game_and_the_energy_losses_and_use_letters_only_in_names():
    core = {"identification": [{"method": m, "mean_segment_accuracy": 0.5} for m in ("nmfp", "dejavu_tuned", "dejavu", "chroma", "encodec", "imagebind")],
            "frame": [{"seg_method": "gated_grid", "id_method": "nmfp", "mean_frame_accuracy": 0.8}],
            "segmentation": [{"method": "energy", "mean": {"3.0s": {"f1": 0.488}}}]}
    ceilings = {"gated_grid": {"a_star": (0.95, 0, 1)}, "energy": {"a_star": (0.717, 0, 1), "track_mixing": 0.236}}
    stats = {"n_items": 2, "n_segments": 10, "hours_evaluated": 1.0, "unannotated_share_mean": 0.1, "segment_sec_median": 10.0}
    out = pf.numbers(core, ceilings, stats, per_game={"doom": 0.98, "clock-tower": 0.5})
    for macro in (r"\PerdaTotal}{0,200}", r"\EnergyPerda}{0,283}", r"\EnergyMisturaFaixas}{0,236}", r"\FronteirasEnergy}{0,488}",
                  r"\PiorJogo}{Clock Tower}", r"\PiorJogoValor}{0,500}", r"\MelhorJogo}{Doom}", r"\MelhorJogoValor}{0,980}"):
        assert macro in out, macro
    import re
    assert all(re.fullmatch(r"[A-Za-z]+", name) for name in re.findall(r"\\newcommand\{\\(\w+)\}", out))     # nomes de macro só com letras


def test_timeline_colors_tracks_and_marks_each_second_right_or_wrong(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "TIMELINE_START", 0)
    monkeypatch.setattr(pf, "TIMELINE_LEN", 10)
    item = pf.TIMELINE_ITEM
    gt_dir = tmp_path / "dataset" / "items" / item
    gt_dir.mkdir(parents=True)
    (gt_dir / "ground_truth.json").write_text(json.dumps({"segments": [
        {"start_time": 0.0, "end_time": 6.0, "file": "a.mp3"}, {"start_time": 6.0, "end_time": 10.0, "file": "b.mp3"}]}), encoding="utf-8")
    runs = tmp_path / "runs"
    runs.mkdir()
    for seg in pf.SEGMENTERS:
        pred = [{"start_time": 0.0, "end_time": 5.0, "pred": "a.mp3"}, {"start_time": 5.0, "end_time": 10.0, "pred": "a.mp3"}]
        (runs / f"{seg}_{pf.TIMELINE_IDENTIFIER}.json").write_text(json.dumps({"items": {item: {"effective_limit_sec": 20.0, "segments": pred}}}), encoding="utf-8")
    data = pf.timeline_data(tmp_path / "dataset", runs)
    tex = pf.fig_timeline(data)
    assert "60\\% certo" in tex                                   # 6 de 10 s: a.mp3 até 6 s e errado de 6 a 10 s
    assert "\\fill[green!45]" in tex and "\\fill[red!45]" in tex and "fill=tc0" in tex and "fill=tc1" in tex
    for seg in pf.SEGMENTERS:
        assert seg.replace("_", r"\_") in tex
