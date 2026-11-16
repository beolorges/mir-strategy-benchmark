import json

import pytest

from mirbench.benchmark.report import (
    IDENTIFICATION_END,
    IDENTIFICATION_START,
    SEGMENTATION_END,
    SEGMENTATION_START,
    build_identification_table,
    build_pipeline_table,
    build_segmentation_table,
    update_readme_tables,
)


def _write(path, name, data):
    (path / name).write_text(json.dumps(data), encoding="utf-8")


def test_build_segmentation_table_formats_and_sorts_by_f1_desc(tmp_path):
    _write(tmp_path, "bench_segmentation_energy.json", {
        "method": "energy",
        "mean": {"0.5s": {"precision": 0.1, "recall": 0.2, "f1": 0.14},
                  "3.0s": {"precision": 0.2, "recall": 0.4, "f1": 0.22}},
    })
    _write(tmp_path, "bench_segmentation_self_similarity.json", {
        "method": "self_similarity",
        "mean": {"0.5s": {"precision": 0.2, "recall": 0.4, "f1": 0.25},
                  "3.0s": {"precision": 0.3, "recall": 0.6, "f1": 0.38}},
    })

    table = build_segmentation_table(tmp_path)
    lines = table.splitlines()

    assert lines[0] == "| Método | P@0.5s | R@0.5s | F1@0.5s | P@3s | R@3s | F1@3s |"
    # self_similarity (F1@3s=0.38) vem antes de energy (0.22)
    assert "self_similarity" in lines[2]
    assert "energy" in lines[3]
    assert "0.380" in lines[2]


def test_build_segmentation_table_empty_dir(tmp_path):
    table = build_segmentation_table(tmp_path)
    assert "results" in table.lower() or "nenhum" in table.lower()


def test_build_identification_table_sorted_by_accuracy_desc(tmp_path):
    _write(tmp_path, "bench_identification_dejavu.json", {
        "method": "dejavu", "mean_segment_accuracy": 0.0516,
    })
    _write(tmp_path, "bench_identification_encodec.json", {
        "method": "encodec", "mean_segment_accuracy": 0.3784,
    })

    table = build_identification_table(tmp_path)
    lines = table.splitlines()

    # sem source_separation: coluna simples
    assert lines[0] == "| Método | segment_accuracy |"
    assert "encodec" in lines[2]
    assert "dejavu" in lines[3]
    assert "0.378" in lines[2]


def test_build_identification_table_leaves_out_source_separation_results(tmp_path):
    """Resultados com source_separation != none não entram na tabela (e não há coluna de separação)."""
    _write(tmp_path, "bench_identification_chroma.json", {
        "method": "chroma", "source_separation": "none", "mean_segment_accuracy": 0.35,
    })
    _write(tmp_path, "bench_identification_chroma_cinematic.json", {
        "method": "chroma", "source_separation": "cinematic", "mean_segment_accuracy": 0.42,
    })

    table = build_identification_table(tmp_path)
    lines = table.splitlines()

    assert lines[0] == "| Método | segment_accuracy |"
    assert len(lines) == 3
    assert "0.350" in lines[2] and "0.420" not in table


def test_build_identification_table_empty_dir(tmp_path):
    table = build_identification_table(tmp_path)
    assert "results" in table.lower() or "nenhum" in table.lower()


README_FIXTURE = """# mirbench

Alguma prosa antes.

## Resultados

### Segmentação

{seg_start}
placeholder antigo de segmentação
{seg_end}

### Identificação

{id_start}
placeholder antigo de identificação
{id_end}

Prosa depois, não deve mudar.
""".format(
    seg_start=SEGMENTATION_START, seg_end=SEGMENTATION_END,
    id_start=IDENTIFICATION_START, id_end=IDENTIFICATION_END,
)


def test_update_readme_tables_only_replaces_marked_sections(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(README_FIXTURE, encoding="utf-8")

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    _write(results_dir, "bench_segmentation_energy.json", {
        "method": "energy",
        "mean": {"0.5s": {"precision": 0.1, "recall": 0.2, "f1": 0.14},
                  "3.0s": {"precision": 0.2, "recall": 0.4, "f1": 0.22}},
    })
    _write(results_dir, "bench_identification_dejavu.json", {
        "method": "dejavu", "mean_segment_accuracy": 0.05,
    })

    update_readme_tables(readme, results_dir=results_dir)

    updated = readme.read_text(encoding="utf-8")
    assert "Alguma prosa antes." in updated
    assert "Prosa depois, não deve mudar." in updated
    assert "placeholder antigo de segmentação" not in updated
    assert "placeholder antigo de identificação" not in updated
    assert "`energy`" in updated
    assert "`dejavu`" in updated


def test_update_readme_tables_raises_if_markers_missing(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# sem marcadores\n", encoding="utf-8")
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    with pytest.raises(ValueError, match="marcador"):
        update_readme_tables(readme, results_dir=results_dir)


# ── tabela de pipeline: frame_accuracy e majority_vote ───────────────────────

def test_build_pipeline_table_frame_only_has_no_majority_section(tmp_path):
    _write(tmp_path, "bench_pipeline_fixed_grid_dejavu_tuned.json", {
        "seg_method": "fixed_grid", "id_method": "dejavu_tuned",
        "source_separation": "none", "mean_frame_accuracy": 0.579,
    })
    table = build_pipeline_table(tmp_path)
    assert "frame_accuracy" in table
    assert "majority" not in table
    assert table.count("`fixed_grid`") == 1


def test_build_pipeline_table_majority_entry_gets_its_own_table_not_a_dash_row(tmp_path):
    _write(tmp_path, "bench_pipeline_fixed_grid_dejavu_tuned.json", {
        "seg_method": "fixed_grid", "id_method": "dejavu_tuned",
        "source_separation": "none", "metric": "frame", "mean_frame_accuracy": 0.579,
    })
    _write(tmp_path, "bench_pipeline_fixed_grid_dejavu_tuned_majority.json", {
        "seg_method": "fixed_grid", "id_method": "dejavu_tuned",
        "source_separation": "none", "metric": "majority",
        "min_confidence": 0.01, "mean_majority_vote_accuracy": 0.614, "mean_coverage": 0.8,
    })
    table = build_pipeline_table(tmp_path)
    frame_part, majority_part = table.split("majority_vote_accuracy", 1)
    assert "0.579" in frame_part
    assert "| - |" not in frame_part.splitlines()[-1]  # nenhuma linha vazia na tabela de frame
    assert "0.614" in majority_part and "0.800" in majority_part and "0.01" in majority_part


def test_build_pipeline_table_majority_without_coverage_or_threshold_shows_dashes(tmp_path):
    _write(tmp_path, "bench_pipeline_a_b_majority.json", {
        "seg_method": "a", "id_method": "b", "source_separation": "none",
        "metric": "majority", "mean_majority_vote_accuracy": 0.614,
    })
    table = build_pipeline_table(tmp_path)
    assert "frame_accuracy" not in table
    row = [l for l in table.splitlines() if "`a`" in l][0]
    assert row == "| `a` | `b` | — | 0.614 | - |"  # sem limiar (—) e sem cobertura (-) registrados


def test_build_pipeline_table_has_no_source_separation_column_and_skips_separated_runs(tmp_path):
    _write(tmp_path, "bench_pipeline_a_b.json", {
        "seg_method": "a", "id_method": "b", "source_separation": "none", "mean_frame_accuracy": 0.5,
    })
    _write(tmp_path, "bench_pipeline_a_b_cinematic.json", {
        "seg_method": "a", "id_method": "b", "source_separation": "cinematic", "mean_frame_accuracy": 0.9,
    })
    table = build_pipeline_table(tmp_path)
    assert "Sep. fontes" not in table and "0.900" not in table
    assert table.splitlines()[0] == "| Segmentador | Identificador | frame_accuracy |"
