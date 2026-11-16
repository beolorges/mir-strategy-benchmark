import json

import numpy as np
import pytest

from experiments.segmentation_ablation import confidence_normalization as cn
from experiments.segmentation_ablation import paper_tables as pt

GT = [(0.0, 10.0, "a"), (10.0, 20.0, "b")]
SEGS = [
    {"start_time": 0.0, "end_time": 10.0, "pred": "a", "confidence": 0.9},
    {"start_time": 10.0, "end_time": 20.0, "pred": "x", "confidence": 0.3},
    {"start_time": 20.0, "end_time": 30.0, "pred": "a", "confidence": 0.1},
]


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def inputs(tmp_path):
    results, exp = tmp_path / "results", tmp_path / "exp"
    results.mkdir(); exp.mkdir()
    _write(results / "bench_segmentation_energy.json", {"method": "energy", "items_evaluated": 3,
           "mean": {"0.5s": {"precision": 0.4, "recall": 0.3, "f1": 0.31}, "3.0s": {"precision": 0.6, "recall": 0.5, "f1": 0.47}}, "items": {}})
    _write(results / "bench_identification_nmfp.json", {"method": "nmfp", "source_separation": "none", "items_evaluated": 3, "mean_segment_accuracy": 0.9, "items": {}})
    _write(results / "bench_identification_nmfp_cinematic.json", {"method": "nmfp", "source_separation": "cinematic", "items_evaluated": 3, "mean_segment_accuracy": 0.1, "items": {}})
    _write(results / "bench_pipeline_gated_grid_nmfp.json", {"seg_method": "gated_grid", "id_method": "nmfp", "source_separation": "none", "metric": "frame",
           "items_evaluated": 3, "mean_frame_accuracy": 0.75, "items": {}})
    _write(results / "bench_pipeline_gated_grid_nmfp_majority.json", {"seg_method": "gated_grid", "id_method": "nmfp", "source_separation": "none", "metric": "majority",
           "min_confidence": None, "items_evaluated": 3, "mean_majority_vote_accuracy": 0.8, "mean_coverage": 1.0, "items": {}})
    comp = {"music_time": 20.0, "music_covered": 20.0, "majority_time": 19.0, "covered": 30.0, "n_segments": 3.0, "limit": 30.0, "silence_covered": 10.0}
    item = {"a_empty": 0.9, "a_track": 0.85, "comp": comp}
    _write(exp / "ceiling_table.json", {"gated_grid": {"i0": item, "i1": item, "i2": item}, "fixed_grid": {"i0": item, "i1": item, "i2": item}})
    gt = {f"i{k}": GT for k in range(3)}
    detail = {f"i{k}": {"effective_limit_sec": 30.0, "segments": SEGS} for k in range(3)}
    cn.dump_json(cn.run_ablation(gt, detail, n_boot=20, seed=0), exp / "norm.json")
    return results, exp


def test_all_tables_are_generated_and_exclude_source_separation(inputs, tmp_path):
    results, exp = inputs
    out = tmp_path / "tables"
    readme = tmp_path / "README.md"
    readme.write_text("# x\n<!-- mirbench:paper:ceiling -->\nvelho\n<!-- /mirbench:paper:ceiling -->\n"
                      "<!-- mirbench:paper:min-confidence -->\nvelho\n<!-- /mirbench:paper:min-confidence -->\nfim\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--normalization", "norm.json", "--tex-dir", str(out), "--readme", str(readme)])
    names = sorted(p.stem for p in out.glob("*.tex"))
    assert names == ["tab_ceiling", "tab_identification", "tab_loss_for_accuracy", "tab_matched_loss", "tab_min_confidence",
                     "tab_pipeline_frame", "tab_pipeline_majority", "tab_pipeline_matrix", "tab_seg_summary", "tab_segmentation"]
    ident = (out / "tab_identification.tex").read_text(encoding="utf-8")
    assert "0.900" in ident and "0.100" not in ident          # a linha cinematic não entra
    frame = (out / "tab_pipeline_frame.tex").read_text(encoding="utf-8")
    assert "\\texttt{gated\\_grid}" in frame and "0.750" in frame and "0.850" in frame and "\\label{tab:pipeline-frame}" in frame
    for tex in out.glob("*.tex"):
        text = tex.read_text(encoding="utf-8")
        assert text.count("\\begin{table}") == 1 and text.count("\\end{table}") == 1
        assert text.count("\\begin{tabular}") == text.count("\\end{tabular}") == 1
        assert "_" not in text.replace("\\_", "").replace("tab_", "").replace("\\texttt", "") or "tab:" in text  # sem '_' solto fora de \_ e rótulos
    text = readme.read_text(encoding="utf-8")
    assert "velho" not in text and "Tetos com classificador perfeito" in text and "Descarte por confiança" in text and text.endswith("fim\n")


def test_per_pipeline_table_is_generated_from_all_normalization_files(inputs, tmp_path):
    results, exp = inputs
    for seg, idm in (("gated_grid", "nmfp"), ("fixed_grid", "chroma")):
        cn.dump_json(cn.run_ablation({f"i{k}": GT for k in range(3)},
                                     {f"i{k}": {"effective_limit_sec": 30.0, "segments": SEGS} for k in range(3)}, n_boot=20, seed=0),
                     exp / f"confidence_normalization_{seg}_{idm}.json")
    out = tmp_path / "tables"
    readme = tmp_path / "README.md"
    readme.write_text("<!-- mirbench:paper:ceiling -->\n<!-- /mirbench:paper:ceiling -->\n<!-- mirbench:paper:min-confidence -->\n<!-- /mirbench:paper:min-confidence -->\n"
                      "<!-- mirbench:paper:min-confidence-all -->\nvelho\n<!-- /mirbench:paper:min-confidence-all -->\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--normalization", "norm.json", "--tex-dir", str(out), "--readme", str(readme)])
    tex = (out / "tab_min_confidence_all.tex").read_text(encoding="utf-8")
    assert "\\texttt{gated\\_grid} & \\texttt{nmfp}" in tex and "\\texttt{fixed\\_grid} & \\texttt{chroma}" in tex
    assert tex.count("\\begin{table}") == 1 and "\\label{tab:min-confidence-all}" in tex
    md = readme.read_text(encoding="utf-8")
    assert "velho" not in md and "`gated_grid` | `nmfp`" in md and "`fixed_grid` | `chroma`" in md


def test_summary_block_goes_to_its_own_file(inputs, tmp_path):
    results, exp = inputs
    results_doc = tmp_path / "results.md"
    results_doc.write_text("<!-- mirbench:paper:ceiling -->\n<!-- /mirbench:paper:ceiling -->\n"
                           "<!-- mirbench:paper:min-confidence -->\n<!-- /mirbench:paper:min-confidence -->\n", encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("# x\n<!-- mirbench:paper:summary -->\nvelho\n<!-- /mirbench:paper:summary -->\nfim\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--normalization", "norm.json",
             "--readme", str(results_doc), "--summary", str(readme)])
    text = readme.read_text(encoding="utf-8")
    assert "velho" not in text and text.endswith("fim\n")
    assert "| `nmfp` | 0.900 |" in text                         # identificação (a linha cinematic não entra)
    assert "0.100" not in text
    assert "| `gated_grid` | — | 0.850 | 0.750 | — | — |" in text  # sem F1 no fixture; teto A*_C e pipeline nmfp; sem dejavu_tuned/chroma
    assert "mirbench:paper:summary" not in results_doc.read_text(encoding="utf-8")


def test_ceiling_block_splits_the_loss_into_three_additive_components(inputs, tmp_path):
    results, exp = inputs
    doc = tmp_path / "results.md"
    doc.write_text("<!-- mirbench:paper:ceiling -->\n<!-- /mirbench:paper:ceiling -->\n"
                   "<!-- mirbench:paper:min-confidence -->\n<!-- /mirbench:paper:min-confidence -->\n", encoding="utf-8")
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--normalization", "norm.json", "--readme", str(doc)])
    text = doc.read_text(encoding="utf-8")
    # fixture: limite 30 s, 10 s de silêncio coberto, música 20 s toda coberta, 19 s na faixa majoritária
    assert "| `gated_grid` | 0.900 (0.900-0.900) | 0.850 (0.850-0.850) | 0.333 | 0.000 | 0.033 |" in text
    assert "pureza" not in text and "trechos/item" not in text
    comps = [{"limit": 30.0, "silence_covered": 10.0, "music_time": 20.0, "music_covered": 18.0, "majority_time": 15.0},
             {"limit": 60.0, "silence_covered": 0.0, "music_time": 40.0, "music_covered": 41.0, "majority_time": 39.0}]
    got = pt.loss_components(comps)
    assert got["loss_silence"] == pytest.approx((10 / 30 + 0) / 2)
    assert got["loss_uncovered"] == pytest.approx((2 / 30 + 0) / 2)          # sobra negativa (GT sobreposto) vira 0
    assert got["loss_mixing"] == pytest.approx((3 / 30 + 2 / 60) / 2)


def test_paired_comparisons_use_the_items_both_methods_have(tmp_path):
    from experiments.segmentation_ablation import paired_comparisons as pc

    def pipe(seg, idn, values):
        _write(tmp_path / f"bench_pipeline_{seg}_{idn}.json",
               {"seg_method": seg, "id_method": idn, "source_separation": "none",
                "items": {k: {"frame_accuracy": v} for k, v in values.items()}})

    pipe("gated_grid", "nmfp", {"a": 0.9, "b": 0.8, "c": 0.7})
    pipe("fixed_grid", "nmfp", {"a": 0.8, "b": 0.8, "d": 0.1})        # só `a` e `b` são comuns; `b` empata
    rows = [r for r in pc.compute_rows(tmp_path) if r["comparison"] == "`gated_grid` − `fixed_grid`" and r["metric"] == "frame_accuracy"]
    assert len(rows) == 1
    r = rows[0]
    assert r["n"] == 2 and r["wins"] == 1 and r["losses"] == 0 and r["diff"] == pytest.approx(0.05)
    text = pc.md_paired(rows)
    assert "+0,050" in text and "1 / 0" in text and "com `nmfp`" in text


def test_identification_table_has_music_time_accuracy_from_runs(inputs, tmp_path):
    results, exp = inputs
    runs = tmp_path / "runs"
    runs.mkdir()
    # 10 s certos e 30 s errados: 0,25 por tempo (o silêncio fora dos segmentos não entra), mesmo com 1 de 2 segmentos certos
    _write(runs / "bench_identification_nmfp.json", {"method": "nmfp", "source_separation": "none", "items": {
        "i0": {"effective_limit_sec": 40.0, "segments": [
            {"start_time": 0.0, "end_time": 10.0, "gt": "a", "pred": "a", "correct": True},
            {"start_time": 10.0, "end_time": 40.0, "gt": "b", "pred": "x", "correct": False}]}}})
    _write(runs / "bench_identification_nmfp_cinematic.json", {"method": "nmfp", "source_separation": "cinematic", "items": {
        "i0": {"effective_limit_sec": 40.0, "segments": [{"start_time": 0.0, "end_time": 10.0, "gt": "a", "pred": "a", "correct": True}]}}})
    assert pt.music_time_accuracy(runs) == {"nmfp": pytest.approx(0.25)}
    out = tmp_path / "tables"
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--normalization", "norm.json", "--runs-dir", str(runs), "--tex-dir", str(out)])
    text = (out / "tab_identification.tex").read_text(encoding="utf-8")
    assert "\\texttt{nmfp} & 0.900 & 0.250" in text and "Music-time accuracy" in text


def test_pipeline_matrix_and_abstention_tables(inputs, tmp_path):
    results, exp = inputs
    runs = tmp_path / "runs"
    runs.mkdir()
    # 10 s certos e 30 s errados em 40 s: 0,25 com as fronteiras do GT como segmentação
    _write(runs / "bench_identification_nmfp.json", {"method": "nmfp", "source_separation": "none", "items": {
        "i0": {"effective_limit_sec": 40.0, "segments": [
            {"start_time": 0.0, "end_time": 10.0, "gt": "a", "pred": "a", "correct": True},
            {"start_time": 10.0, "end_time": 40.0, "gt": "b", "pred": "x", "correct": False}]}}})
    assert pt.gt_boundary_frame_accuracy(runs) == {"nmfp": pytest.approx(0.25)}
    cn.dump_json(cn.run_ablation({f"i{k}": GT for k in range(3)}, {f"i{k}": {"effective_limit_sec": 30.0, "segments": SEGS} for k in range(3)}, n_boot=20, seed=0),
                 exp / "confidence_normalization_gated_grid_nmfp.json")
    out = tmp_path / "tables"
    pt.main(["--results-dir", str(results), "--exp-results", str(exp), "--normalization", "norm.json", "--runs-dir", str(runs), "--tex-dir", str(out)])
    matrix = (out / "tab_pipeline_matrix.tex").read_text(encoding="utf-8")
    assert "\\texttt{gated\\_grid} & 0.850 & 0.750" in matrix and "Annotated boundaries & 1.000 & 0.250" in matrix
    assert "\\label{tab:pipeline}" in matrix
    # segundo bloco: predicted-segment accuracy (o fixture tem 0,800 para gated_grid x nmfp) e, nas fronteiras anotadas, a segment accuracy (0,900)
    assert "\\emph{Predicted-segment accuracy}" in matrix and "\\texttt{gated\\_grid} & -- & 0.800" in matrix
    assert "Annotated boundaries & -- & 0.900" in matrix
    assert "\\texttt{imagebind}" in matrix and matrix.count("\\midrule") == 2   # abaixo do cabeçalho e entre os dois blocos
    abstention = (out / "tab_abstention.tex").read_text(encoding="utf-8")
    assert "\\label{tab:abstention}" in abstention and "\\texttt{gated\\_grid} & \\texttt{nmfp}" in abstention
    assert abstention.count("\\begin{table}") == 1 and abstention.count("\\begin{tabular}") == abstention.count("\\end{tabular}") == 1


def test_replace_block_requires_the_markers():
    with pytest.raises(ValueError):
        pt.replace_block("sem marcadores", "ceiling", "x")
