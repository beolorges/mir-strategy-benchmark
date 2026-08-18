import json
import sys

import mirbench.benchmark.identification as ident_bench
import mirbench.benchmark.segmentation as seg_bench
from mirbench.benchmark.report import (
    IDENTIFICATION_END,
    IDENTIFICATION_START,
    SEGMENTATION_END,
    SEGMENTATION_START,
)
from mirbench.cli.main import main
from mirbench.identification import IDENTIFIERS
from mirbench.schemas import (
    IdentificationResult,
    LabeledSegment,
    Segment,
    SegmentationResult,
)
from mirbench.segmentation import SEGMENTERS


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["mirbench", *argv])
    main()


def _fake_perfect_segment_item(item, method, limit=None):
    gt = item.ground_truth()
    return SegmentationResult(
        item_id=gt.item_id,
        video_file=gt.video_file,
        method=method,
        segments=[Segment(start_time=s.start_time, end_time=s.end_time) for s in gt.segments],
    )


def _fake_identify_item(item, method, limit=None, source_separation="none"):
    gt = item.ground_truth()
    return IdentificationResult(
        item_id=gt.item_id,
        video_file=gt.video_file,
        method=method,
        segments=[
            LabeledSegment(start_time=s.start_time, end_time=s.end_time, file=s.file)
            for s in gt.segments
        ],
    )


def _readme_with_markers(path):
    path.write_text(
        f"# proj\n\n{SEGMENTATION_START}\nold seg\n{SEGMENTATION_END}\n\n"
        f"{IDENTIFICATION_START}\nold id\n{IDENTIFICATION_END}\n",
        encoding="utf-8",
    )


def test_bench_all_runs_every_method_and_updates_readme(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_perfect_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    results_dir = tmp_path / "results"
    readme = tmp_path / "README.md"
    _readme_with_markers(readme)

    _run(monkeypatch, [
        "bench-all", "--dataset", str(dataset_root),
        "--results-dir", str(results_dir), "--readme", str(readme),
    ])

    # Um JSON por método registrado, dos dois lados.
    for method in SEGMENTERS:
        assert (results_dir / f"bench_segmentation_{method}.json").exists()
    for method in IDENTIFIERS:
        assert (results_dir / f"bench_identification_{method}.json").exists()

    updated = readme.read_text(encoding="utf-8")
    assert "old seg" not in updated
    assert "old id" not in updated


def test_bench_all_continues_past_a_failing_method(dataset_root, tmp_path, monkeypatch, capsys):
    def _boom_identify(item, method, limit=None, source_separation="none"):
        if method == "dejavu":
            raise RuntimeError("MySQL fora do ar")
        return _fake_identify_item(item, method, limit=limit)

    monkeypatch.setattr(seg_bench, "segment_item", _fake_perfect_segment_item)
    monkeypatch.setattr(ident_bench, "identify_item", _boom_identify)

    results_dir = tmp_path / "results"
    readme = tmp_path / "README.md"
    _readme_with_markers(readme)

    _run(monkeypatch, [
        "bench-all", "--dataset", str(dataset_root),
        "--results-dir", str(results_dir), "--readme", str(readme),
    ])

    # dejavu falhou e não gerou JSON, mas os outros métodos seguiram.
    assert not (results_dir / "bench_identification_dejavu.json").exists()
    assert (results_dir / "bench_identification_chroma.json").exists()

    out = capsys.readouterr().out
    assert "FALHOU" in out
    assert "dejavu" in out


def test_bench_all_reuses_cache_on_rerun(dataset_root, tmp_path, monkeypatch):
    seg_calls, id_calls = [], []

    def _seg_spy(item, method, limit=None):
        seg_calls.append((method, item.item_id))
        return _fake_perfect_segment_item(item, method, limit=limit)

    def _id_spy(item, method, limit=None, source_separation="none"):
        id_calls.append((method, item.item_id))
        return _fake_identify_item(item, method, limit=limit)

    monkeypatch.setattr(seg_bench, "segment_item", _seg_spy)
    monkeypatch.setattr(ident_bench, "identify_item", _id_spy)

    results_dir = tmp_path / "results"
    readme = tmp_path / "README.md"
    _readme_with_markers(readme)

    argv = [
        "bench-all", "--dataset", str(dataset_root),
        "--results-dir", str(results_dir), "--readme", str(readme),
    ]
    _run(monkeypatch, argv)
    assert seg_calls and id_calls

    seg_calls.clear()
    id_calls.clear()
    _run(monkeypatch, argv)
    assert seg_calls == []
    assert id_calls == []
