import json

import numpy as np
import pytest
import soundfile as sf

from mirbench.dataset import load_item
from mirbench.schemas import IdentificationResult, LabeledSegment
from mirbench.silence import (BACKUP_NAME, SILENCE_FILE, add_silence_class, fill_ground_truth, remove_silence_class,
                              silence_gaps, strip_silence, write_silence_reference)


def _gt(*spans):
    return IdentificationResult(item_id="x", video_file="video.mp4", method="ground_truth",
                                segments=[LabeledSegment(start_time=a, end_time=b, file=f) for a, b, f in spans])


def test_gaps_cover_the_start_and_the_spaces_between_segments_but_not_after_the_last():
    assert silence_gaps([(5.0, 10.0), (20.0, 30.0)]) == [(0.0, 5.0), (10.0, 20.0)]


def test_gaps_shorter_than_the_minimum_are_left_out():
    assert silence_gaps([(0.0, 10.0), (10.4, 20.0), (22.0, 30.0)], min_gap=1.0) == [(20.0, 22.0)]


def test_overlapping_segments_count_as_one_coverage():
    assert silence_gaps([(0.0, 20.0), (5.0, 10.0), (25.0, 30.0)]) == [(20.0, 25.0)]


def test_fill_adds_silence_segments_in_time_order_and_is_idempotent():
    gt = _gt((5.0, 10.0, "a.mp3"), (20.0, 30.0, "b.mp3"))
    once = fill_ground_truth(gt)
    assert [(s.start_time, s.end_time, s.file) for s in once.segments] == [
        (0.0, 5.0, SILENCE_FILE), (5.0, 10.0, "a.mp3"), (10.0, 20.0, SILENCE_FILE), (20.0, 30.0, "b.mp3")]
    assert once.segments[0].duration == pytest.approx(5.0)
    assert fill_ground_truth(once) == once


def test_filled_gt_has_no_gaps_longer_than_the_minimum():
    gt = fill_ground_truth(_gt((2.0, 10.0, "a.mp3"), (12.5, 30.0, "b.mp3")))
    ends = [0.0] + [s.end_time for s in gt.segments]
    starts = [s.start_time for s in gt.segments]
    assert all(b - a < 1e-6 for a, b in zip(ends, starts))


def test_silence_reference_is_digital_silence(tmp_path):
    path = write_silence_reference(tmp_path / "silence.wav", seconds=2.0, sr=8000)
    y, sr = sf.read(path)
    assert sr == 8000 and len(y) == 16000 and not np.any(y)


def test_add_silence_writes_reference_and_gt_and_keeps_a_backup(dataset_root):
    item = load_item(dataset_root, "item-a")
    before = json.loads(item.ground_truth_path.read_text(encoding="utf-8"))
    summary = add_silence_class(item, seconds=3.0)
    assert (item.references_dir / SILENCE_FILE).is_file()
    assert json.loads((item.root / BACKUP_NAME).read_text(encoding="utf-8")) == before
    assert any(s.file == SILENCE_FILE for s in item.ground_truth().segments) == (summary["silence_segments"] > 0)
    again = add_silence_class(item, seconds=3.0)
    assert again["silence_segments"] == summary["silence_segments"]
    assert json.loads((item.root / BACKUP_NAME).read_text(encoding="utf-8")) == before   # o backup é o original, não o preenchido


def test_dry_run_changes_nothing(dataset_root):
    item = load_item(dataset_root, "item-a")
    before = item.ground_truth_path.read_text(encoding="utf-8")
    add_silence_class(item, dry_run=True)
    assert item.ground_truth_path.read_text(encoding="utf-8") == before
    assert not (item.references_dir / SILENCE_FILE).exists() and not (item.root / BACKUP_NAME).exists()


def test_strip_silence_keeps_only_the_music():
    gt = fill_ground_truth(_gt((5.0, 10.0, "a.mp3"), (20.0, 30.0, "b.mp3")))
    assert [(s.start_time, s.end_time, s.file) for s in strip_silence(gt).segments] == [(5.0, 10.0, "a.mp3"), (20.0, 30.0, "b.mp3")]


def _item_with_gaps(dataset_root):
    item = load_item(dataset_root, "item-a")
    _gt((5.0, 10.0, "a.mp3"), (20.0, 30.0, "b.mp3")).save(item.ground_truth_path)
    return item


def test_remove_silence_restores_the_music_only_gt_and_drops_the_redundant_backup(dataset_root):
    item = _item_with_gaps(dataset_root)
    before = json.loads(item.ground_truth_path.read_text(encoding="utf-8"))
    add_silence_class(item, seconds=3.0)
    summary = remove_silence_class(item)
    assert summary["silence_segments"] > 0
    assert json.loads(item.ground_truth_path.read_text(encoding="utf-8")) == before
    assert not (item.root / BACKUP_NAME).exists()                      # era uma cópia do próprio GT
    assert (item.references_dir / SILENCE_FILE).is_file()              # a referência fica, a menos que se peça
    assert remove_silence_class(item)["silence_segments"] == 0         # idempotente


def test_remove_silence_can_drop_the_reference_and_keeps_a_backup_that_differs(dataset_root):
    item = _item_with_gaps(dataset_root)
    add_silence_class(item, seconds=3.0)
    (item.root / BACKUP_NAME).write_text(json.dumps({"item_id": "x", "video_file": "video.mp4", "method": "m", "segments": []}), encoding="utf-8")
    cache = item.references_dir / ".nmfp_cache"
    cache.mkdir()
    (cache / "silence.npy").write_bytes(b"x")
    remove_silence_class(item, drop_reference=True)
    assert not (item.references_dir / SILENCE_FILE).exists()
    assert not (cache / "silence.npy").exists()
    assert (item.root / BACKUP_NAME).exists()                           # diferente do GT: não é cópia, não se apaga


def test_remove_silence_dry_run_changes_nothing(dataset_root):
    item = _item_with_gaps(dataset_root)
    add_silence_class(item, seconds=3.0)
    before = item.ground_truth_path.read_text(encoding="utf-8")
    remove_silence_class(item, dry_run=True)
    assert item.ground_truth_path.read_text(encoding="utf-8") == before
