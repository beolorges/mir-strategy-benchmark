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
                     "tab_pipeline_frame", "tab_pipeline_majority", "tab_segmentation"]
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


def test_replace_block_requires_the_markers():
    with pytest.raises(ValueError):
        pt.replace_block("sem marcadores", "ceiling", "x")
