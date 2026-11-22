import json

import pytest

from experiments.segmentation_ablation import paper_tables as pt


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _ident(method, acc, separation="none"):
    return {"method": method, "source_separation": separation, "items_evaluated": 2, "mean_segment_accuracy": acc,
            "items": {"bust-a-move": {"segment_accuracy": acc}, "simcity": {"segment_accuracy": acc - 0.2}}}


@pytest.fixture
def inputs(tmp_path):
    results, exp = tmp_path / "results", tmp_path / "exp"
    results.mkdir(); exp.mkdir()
    _write(results / "bench_segmentation_energy.json", {"method": "energy", "items_evaluated": 3,
           "mean": {"0.5s": {"precision": 0.4, "recall": 0.3, "f1": 0.31}, "3.0s": {"precision": 0.6, "recall": 0.5, "f1": 0.47}}, "items": {}})
    _write(results / "bench_identification_nmfp.json", _ident("nmfp", 0.9))
    _write(results / "bench_identification_nmfp_cinematic.json", _ident("nmfp", 0.1, separation="cinematic"))
    _write(results / "bench_pipeline_gated_grid_nmfp.json", {"seg_method": "gated_grid", "id_method": "nmfp", "source_separation": "none", "metric": "frame",
           "items_evaluated": 3, "mean_frame_accuracy": 0.75, "items": {}})
    item = {"a_star": 0.85, "music_uncovered": 0.05, "silence_mixing": 0.04, "track_mixing": 0.06, "n_segments": 3.0}
    _write(exp / "ceiling_table.json", {"gated_grid": {"i0": item, "i1": item, "i2": item}, "fixed_grid": {"i0": item, "i1": item, "i2": item}})
    return results, exp


def test_all_tables_are_generated_and_exclude_source_separation(inputs, tmp_path):
    results, exp = inputs
    out = tmp_path / "tables"
    readme = tmp_path / "README.md"
    readme.write_text("# x\n<!-- mirbench:paper:ceiling -->\nvelho\n<!-- /mirbench:paper:ceiling -->\nfim\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--tex-dir", str(out), "--readme", str(readme)])
    assert sorted(p.stem for p in out.glob("*.tex")) == ["tab_heatmap", "tab_identification", "tab_pipeline_matrix", "tab_seg_summary", "tab_segmentation"]
    ident = (out / "tab_identification.tex").read_text(encoding="utf-8")
    assert "0.900" in ident and "0.100" not in ident          # a linha cinematic não entra
    for tex in out.glob("*.tex"):
        text = tex.read_text(encoding="utf-8")
        assert text.count("\\begin{table}") == 1 and text.count("\\end{table}") == 1
        assert text.count("\\begin{tabular}") == text.count("\\end{tabular}") == 1
    text = readme.read_text(encoding="utf-8")
    assert "velho" not in text and "Teto `A*`" in text and text.endswith("fim\n")


def test_ceiling_block_and_table_show_the_ceiling_and_the_three_losses(inputs, tmp_path):
    results, exp = inputs
    doc, out = tmp_path / "results.md", tmp_path / "tables"
    doc.write_text("<!-- mirbench:paper:ceiling -->\n<!-- /mirbench:paper:ceiling -->\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--readme", str(doc), "--tex-dir", str(out)])
    assert "| `gated_grid` | 0.850 (0.850-0.850) | 0.050 | 0.040 | 0.060 |" in doc.read_text(encoding="utf-8")
    tex = (out / "tab_seg_summary.tex").read_text(encoding="utf-8")
    assert "\\texttt{gated\\_grid} & 0.850 & 0.050 & 0.040 & 0.060" in tex and "F1" not in tex      # a tabela do paper não traz o F1
    assert "Music uncovered" in tex and "Silence--music mixing" in tex and "Track mixing" in tex
    assert "Silence covered" not in tex


def test_summary_block_goes_to_its_own_file(inputs, tmp_path):
    results, exp = inputs
    results_doc = tmp_path / "results.md"
    results_doc.write_text("<!-- mirbench:paper:ceiling -->\n<!-- /mirbench:paper:ceiling -->\n", encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("# x\n<!-- mirbench:paper:summary -->\nvelho\n<!-- /mirbench:paper:summary -->\nfim\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--readme", str(results_doc), "--summary", str(readme)])
    text = readme.read_text(encoding="utf-8")
    assert "velho" not in text and text.endswith("fim\n")
    assert "| `nmfp` | 0.900 |" in text and "0.100" not in text
    assert "| `gated_grid` | — | 0.850 | 0.750 | — | — |" in text  # sem F1 no fixture; teto A* e pipeline nmfp; sem dejavu_tuned/chroma
    assert "mirbench:paper:summary" not in results_doc.read_text(encoding="utf-8")


def test_paired_comparisons_use_the_items_both_methods_have(tmp_path):
    from experiments.segmentation_ablation import paired_comparisons as pc

    def pipe(seg, idn, values):
        _write(tmp_path / f"bench_pipeline_{seg}_{idn}.json",
               {"seg_method": seg, "id_method": idn, "source_separation": "none",
                "items": {k: {"frame_accuracy": v} for k, v in values.items()}})

    pipe("gated_grid", "nmfp", {"a": 0.9, "b": 0.8, "c": 0.7})
    pipe("fixed_grid", "nmfp", {"a": 0.8, "b": 0.8, "d": 0.1})        # só `a` e `b` são comuns; `b` empata
    rows = [r for r in pc.compute_rows(tmp_path, tmp_path) if r["comparison"] == "`gated_grid` − `fixed_grid`" and r["metric"] == "frame_accuracy"]
    assert len(rows) == 1
    r = rows[0]
    assert r["n"] == 2 and r["wins"] == 1 and r["losses"] == 0 and r["diff"] == pytest.approx(0.05)
    text = pc.md_paired(rows)
    assert "+0,050" in text and "1 / 0" in text and "com `nmfp`" in text


def test_paired_ceiling_rows_read_a_star(tmp_path):
    from experiments.segmentation_ablation import paired_comparisons as pc

    _write(tmp_path / "ceiling_table.json", {"gated_grid": {"a": {"a_star": 0.9}, "b": {"a_star": 0.8}},
                                              "fixed_grid": {"a": {"a_star": 0.8}, "b": {"a_star": 0.8}}})
    rows = [r for r in pc.compute_rows(tmp_path, tmp_path) if r["metric"] == "A*" and r["comparison"] == "`gated_grid` − `fixed_grid`"]
    assert len(rows) == 1 and rows[0]["diff"] == pytest.approx(0.05) and rows[0]["wins"] == 1


def _runs(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    # 10 s certos, 30 s errados e 10 s de silêncio certo em 50 s: 0,20 + 0,20 por tempo = 0,40 de 1,00; 2 de 3 segmentos certos
    _write(runs / "bench_identification_nmfp.json", {"method": "nmfp", "source_separation": "none", "items": {
        "i0": {"effective_limit_sec": 50.0, "segments": [
            {"start_time": 0.0, "end_time": 10.0, "gt": "a", "pred": "a", "correct": True},
            {"start_time": 10.0, "end_time": 40.0, "gt": "b", "pred": "x", "correct": False},
            {"start_time": 40.0, "end_time": 50.0, "gt": "silence.wav", "pred": "silence.wav", "correct": True}]}}})
    _write(runs / "bench_identification_nmfp_cinematic.json", {"method": "nmfp", "source_separation": "cinematic", "items": {
        "i0": {"effective_limit_sec": 40.0, "segments": [{"start_time": 0.0, "end_time": 10.0, "gt": "a", "pred": "a", "correct": True}]}}})
    return runs


def test_time_accuracy_comes_from_runs_with_silence_as_a_class_and_the_paper_table_has_only_segment_accuracy(inputs, tmp_path):
    results, exp = inputs
    runs = _runs(tmp_path)
    assert pt.time_accuracy(runs) == {"nmfp": pytest.approx(20 / 50)}
    out = tmp_path / "tables"
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--runs-dir", str(runs), "--tex-dir", str(out)])
    text = (out / "tab_identification.tex").read_text(encoding="utf-8")
    assert "\\texttt{nmfp} & 0.900\\\\" in text and "Time-weighted" not in text and "{lc}" in text     # só o segment accuracy


def test_pipeline_matrix_has_one_block_the_ceiling_and_the_annotated_boundaries_row(inputs, tmp_path):
    results, exp = inputs
    runs = _runs(tmp_path)
    assert pt.gt_boundary_frame_accuracy(runs) == {"nmfp": pytest.approx(20 / 50)}
    out = tmp_path / "tables"
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--runs-dir", str(runs), "--tex-dir", str(out)])
    matrix = (out / "tab_pipeline_matrix.tex").read_text(encoding="utf-8")
    assert "\\texttt{gated\\_grid} & 0.850 & 0.750" in matrix and "Annotated boundaries & 1.000 & 0.400" in matrix
    assert "\\label{tab:pipeline}" in matrix and "\\texttt{imagebind}" in matrix
    assert "Predicted-segment" not in matrix and matrix.count("\\midrule") == 2   # abaixo do cabeçalho e antes das fronteiras anotadas


def test_heatmap_shades_each_game_by_its_accuracy_and_orders_games_by_the_mean(inputs, tmp_path):
    results, exp = inputs
    out, doc = tmp_path / "tables", tmp_path / "results.md"
    doc.write_text("<!-- mirbench:paper:ceiling -->\n<!-- /mirbench:paper:ceiling -->\n<!-- mirbench:paper:heatmap -->\n<!-- /mirbench:paper:heatmap -->\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--tex-dir", str(out), "--readme", str(doc)])
    tex = (out / "tab_heatmap.tex").read_text(encoding="utf-8")
    assert tex.index("Bust-A-Move") < tex.index("SimCity")                     # 0,900 antes de 0,700
    assert "\\cellcolor{blue!58}0.900" in tex and "\\cellcolor{blue!46}0.700" in tex   # 65 * 0,9 = 58,5 -> 58 (arredonda para par); 65 * 0,7 = 45,5 -> 46
    assert "Mean & 0.800" in tex and "\\label{tab:heatmap}" in tex
    md = doc.read_text(encoding="utf-8")
    assert "Acerto por jogo" in md and "| Bust-A-Move | 0.900 |" in md and "| SimCity | 0.700 |" in md


def test_doc_blocks_for_time_accuracy_and_pipeline_matrix_are_filled_only_when_their_markers_exist(inputs, tmp_path):
    results, exp = inputs
    runs = _runs(tmp_path)
    doc = tmp_path / "results.md"
    doc.write_text("<!-- mirbench:paper:ceiling -->\n<!-- /mirbench:paper:ceiling -->\n"
                   "<!-- mirbench:paper:identification-time -->\nvelho\n<!-- /mirbench:paper:identification-time -->\n"
                   "<!-- mirbench:paper:pipeline-matrix -->\nvelho\n<!-- /mirbench:paper:pipeline-matrix -->\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--runs-dir", str(runs), "--readme", str(doc)])
    text = doc.read_text(encoding="utf-8")
    assert "velho" not in text
    assert "| `nmfp` | 0.400 | 0.400 |" in text
    assert "| `gated_grid` | 0.850 | 0.750 | — | — | — | — | — |" in text
    assert "| **fronteiras anotadas** | 1.000 | 0.400 |" in text
    # sem os marcadores o documento não ganha os blocos
    bare = tmp_path / "bare.md"
    bare.write_text("<!-- mirbench:paper:ceiling -->\n<!-- /mirbench:paper:ceiling -->\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--runs-dir", str(runs), "--readme", str(bare)])
    assert "Pipeline completo" not in bare.read_text(encoding="utf-8")


def test_pipeline_heatmap_has_one_column_per_identifier_run_with_the_segmenter(tmp_path):
    results = tmp_path / "results"
    results.mkdir()

    def pipe(seg, idn, values, metric="frame"):
        _write(results / f"bench_pipeline_{seg}_{idn}_{metric}.json", {"seg_method": seg, "id_method": idn, "source_separation": "none", "metric": metric,
               "items": {k: {"frame_accuracy": v} for k, v in values.items()}})

    pipe("gated_grid", "nmfp", {"i0": 0.9, "i1": 0.7})
    pipe("gated_grid", "dejavu", {"i0": 0.5, "i1": 0.3})
    pipe("gated_grid", "chroma", {"i0": 0.1}, metric="majority")      # só a métrica frame entra
    pipe("fixed_grid", "encodec", {"i0": 0.4, "i1": 0.4})            # outro segmentador não entra
    acc = pt.pipeline_item_accuracy(results)
    assert acc == {"nmfp": {"i0": 0.9, "i1": 0.7}, "dejavu": {"i0": 0.5, "i1": 0.3}}
    tex = pt.tex_heatmap(acc, caption=pt.pipeline_heatmap_caption(acc), label="tab:heatmap-pipeline")
    assert "\\label{tab:heatmap-pipeline}" in tex and "gated\\_grid" in tex and "followed by each identifier" in tex
    assert tex.index("I0 &") < tex.index("I1 &")                                    # ordem decrescente da média
    assert "\\cellcolor{blue!58}0.900" in tex and "\\texttt{nmfp} & \\texttt{dejavu}" in tex and "chroma" not in tex
    forced = pt.tex_heatmap(acc, order=["i1", "i0", "i9"])                           # ordem imposta; jogo sem dados (i9) é ignorado
    assert forced.index("I1 &") < forced.index("I0 &") and "I9" not in forced
    ident = {"nmfp": {"i0": 0.2, "i1": 0.9}}                                         # o heatmap do pipeline usa a ordem do de identificação
    assert pt.game_order(ident) == ["i1", "i0"]
    md = pt.md_heatmap(acc, title=pt.PIPELINE_HEATMAP_TITLE)
    assert "Pipeline `gated_grid`" in md and "| I0 | 0.900 | 0.500 |" in md and "| **média** | 0.800 | 0.400 |" in md


def test_pipeline_heatmap_ceiling_column(tmp_path):
    acc = {"nmfp": {"i0": 0.9, "i1": 0.7}, "dejavu": {"i0": 0.5, "i1": 0.3}}
    ceiling = {"i0": 0.95, "i1": 0.80}
    tex = pt.tex_heatmap(acc, caption=pt.pipeline_heatmap_caption(acc, True), ceiling=ceiling)
    assert "Game & $A^{*}$ & \\texttt{nmfp}" in tex and "I0 & \\cellcolor{blue!62}0.950 & \\cellcolor{blue!58}0.900" in tex
    assert "Mean & 0.875 & 0.800 & 0.400" in tex and "c@{\\hspace{10pt}}cc" in tex and "no cell in its row can exceed it" in tex
    plain = pt.tex_heatmap(acc)                                                       # sem teto: tabela como antes
    assert "A^{*}" not in plain and "{lcc}" in plain
    md = pt.md_heatmap(acc, ceiling=ceiling)
    assert "| Jogo | A* | `nmfp` | `dejavu` |" in md and "| I0 | 0.950 | 0.900 | 0.500 |" in md and "| **média** | 0.875 | 0.800 | 0.400 |" in md
    path = tmp_path / "ceiling_table.json"
    _write(path, {"gated_grid": {"i0": {"a_star": 0.95}, "i1": {"a_star": 0.8}}, "fixed_grid": {"i0": {"a_star": 0.1}}})
    assert pt.item_ceiling(path) == ceiling


def test_replace_block_requires_the_markers():
    with pytest.raises(ValueError):
        pt.replace_block("sem marcadores", "ceiling", "x")
