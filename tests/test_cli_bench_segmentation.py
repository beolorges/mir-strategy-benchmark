import json
import sys

import mirbench.benchmark.segmentation as seg_bench
from mirbench.cli.main import main
from mirbench.schemas import Segment, SegmentationResult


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


def test_bench_segmentation_writes_json(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_perfect_segment_item)

    out = tmp_path / "bench.json"
    _run(monkeypatch, [
        "bench-segmentation", "--dataset", str(dataset_root),
        "--method", "self_similarity", "-o", str(out),
    ])

    payload = json.loads(out.read_text())
    assert payload["items_evaluated"] == 2
    assert payload["mean"]["0.5s"]["f1"] == 1.0


def test_bench_segmentation_without_output_still_runs(dataset_root, monkeypatch, capsys):
    monkeypatch.setattr(seg_bench, "segment_item", _fake_perfect_segment_item)

    _run(monkeypatch, [
        "bench-segmentation", "--dataset", str(dataset_root), "--method", "self_similarity",
    ])
    out = capsys.readouterr().out
    assert "f1=1.000" in out


def test_bench_segmentation_reuses_output_as_cache_on_rerun(dataset_root, tmp_path, monkeypatch):
    calls = []

    def _spy(item, method, limit=None):
        calls.append(item.item_id)
        return _fake_perfect_segment_item(item, method, limit=limit)

    monkeypatch.setattr(seg_bench, "segment_item", _spy)
    out = tmp_path / "bench.json"

    _run(monkeypatch, [
        "bench-segmentation", "--dataset", str(dataset_root),
        "--method", "self_similarity", "-o", str(out),
    ])
    assert sorted(calls) == ["item-a", "item-b"]

    calls.clear()
    _run(monkeypatch, [
        "bench-segmentation", "--dataset", str(dataset_root),
        "--method", "self_similarity", "-o", str(out),
    ])
    assert calls == []  # tudo veio do cache (o mesmo -o de antes)


def test_bench_segmentation_force_ignores_cache(dataset_root, tmp_path, monkeypatch):
    calls = []

    def _spy(item, method, limit=None):
        calls.append(item.item_id)
        return _fake_perfect_segment_item(item, method, limit=limit)

    monkeypatch.setattr(seg_bench, "segment_item", _spy)
    out = tmp_path / "bench.json"

    _run(monkeypatch, [
        "bench-segmentation", "--dataset", str(dataset_root),
        "--method", "self_similarity", "-o", str(out),
    ])
    calls.clear()
    _run(monkeypatch, [
        "bench-segmentation", "--dataset", str(dataset_root),
        "--method", "self_similarity", "-o", str(out), "--force",
    ])
    assert sorted(calls) == ["item-a", "item-b"]
