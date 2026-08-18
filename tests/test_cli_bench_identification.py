import json
import sys

import numpy as np

import mirbench.benchmark.identification as ident_bench
import mirbench.preprocessing.source_separation as sep_mod
from mirbench.cli.main import main
from mirbench.schemas import IdentificationResult, LabeledSegment


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["mirbench", *argv])
    main()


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


def test_bench_identification_writes_json(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    out = tmp_path / "bench.json"
    _run(monkeypatch, [
        "bench-identification", "--dataset", str(dataset_root),
        "--method", "dejavu", "-o", str(out),
    ])

    payload = json.loads(out.read_text())
    assert payload["items_evaluated"] == 2
    assert payload["mean_segment_accuracy"] == 1.0


def test_bench_identification_without_output_still_runs(dataset_root, monkeypatch, capsys):
    monkeypatch.setattr(ident_bench, "identify_item", _fake_identify_item)

    _run(monkeypatch, [
        "bench-identification", "--dataset", str(dataset_root), "--method", "dejavu",
    ])
    out = capsys.readouterr().out
    assert "segment_accuracy=1.0" in out


def test_bench_identification_reuses_output_as_cache_on_rerun(dataset_root, tmp_path, monkeypatch):
    calls = []

    def _spy(item, method, limit=None, source_separation="none"):
        calls.append(item.item_id)
        return _fake_identify_item(item, method, limit=limit)

    monkeypatch.setattr(ident_bench, "identify_item", _spy)
    out = tmp_path / "bench.json"

    _run(monkeypatch, [
        "bench-identification", "--dataset", str(dataset_root),
        "--method", "dejavu", "-o", str(out),
    ])
    assert sorted(calls) == ["item-a", "item-b"]

    calls.clear()
    _run(monkeypatch, [
        "bench-identification", "--dataset", str(dataset_root),
        "--method", "dejavu", "-o", str(out),
    ])
    assert calls == []


def test_bench_identification_force_items_recomputes_only_those(dataset_root, tmp_path, monkeypatch):
    calls = []

    def _spy(item, method, limit=None, source_separation="none"):
        calls.append(item.item_id)
        return _fake_identify_item(item, method, limit=limit)

    monkeypatch.setattr(ident_bench, "identify_item", _spy)
    out = tmp_path / "bench.json"

    _run(monkeypatch, [
        "bench-identification", "--dataset", str(dataset_root),
        "--method", "dejavu", "-o", str(out),
    ])
    calls.clear()
    _run(monkeypatch, [
        "bench-identification", "--dataset", str(dataset_root),
        "--method", "dejavu", "-o", str(out), "--force-items", "item-a",
    ])
    assert calls == ["item-a"]


def test_bench_identification_source_separation_cinematic(dataset_root, tmp_path, monkeypatch):
    """--source-separation cinematic propaga source_separation="cinematic" para identify_item."""
    sep_values = []

    def _spy_identify(item, method, limit=None, source_separation="none"):
        sep_values.append(source_separation)
        return _fake_identify_item(item, method, limit=limit)

    monkeypatch.setattr(ident_bench, "identify_item", _spy_identify)

    out = tmp_path / "bench_sep.json"
    _run(monkeypatch, [
        "bench-identification", "--dataset", str(dataset_root),
        "--method", "chroma", "-o", str(out),
        "--source-separation", "cinematic",
    ])

    assert all(v == "cinematic" for v in sep_values)
    assert len(sep_values) == 2
