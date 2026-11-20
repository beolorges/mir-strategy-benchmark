import importlib.util
from pathlib import Path

import pytest

from mirbench.schemas import IdentificationResult, LabeledSegment
from mirbench.silence import SILENCE_FILE, fill_ground_truth

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "apply_gt_additions.py"
spec = importlib.util.spec_from_file_location("apply_gt_additions", SCRIPT)
apply = importlib.util.module_from_spec(spec)
spec.loader.exec_module(apply)


def _gt(*parts):
    return IdentificationResult(item_id="x", video_file="video.mp4", method="ground_truth",
                                segments=[LabeledSegment(start_time=a, end_time=b, file=f, confidence=None) for a, b, f in parts])


def _add(start, end, file="b.mp3"):
    return {"id": "t", "item": "x", "start": start, "end": end, "file": file}


def test_addition_splits_the_silence_gap_and_keeps_order():
    base = fill_ground_truth(_gt((0, 10, "a.mp3"), (50, 60, "c.mp3")))
    music = apply.with_additions(base, [_add(20, 30)])
    assert [(s.start_time, s.end_time, s.file) for s in music.segments] == [(0, 10, "a.mp3"), (20, 30, "b.mp3"), (50, 60, "c.mp3")]
    refilled = fill_ground_truth(music)
    assert [(s.start_time, s.end_time) for s in refilled.segments if s.file == SILENCE_FILE] == [(10, 20), (30, 50)]


def test_addition_over_annotated_music_is_rejected():
    base = fill_ground_truth(_gt((0, 10, "a.mp3"), (50, 60, "c.mp3")))
    with pytest.raises(ValueError, match="já tem música anotada"):
        apply.with_additions(base, [_add(8, 20)])


def test_applying_the_same_addition_twice_changes_nothing():
    base = fill_ground_truth(_gt((0, 10, "a.mp3"), (50, 60, "c.mp3")))
    once = apply.with_additions(base, [_add(20, 30)])
    twice = apply.with_additions(fill_ground_truth(once), [_add(20, 30)])
    assert [(s.start_time, s.end_time, s.file) for s in twice.segments] == [(s.start_time, s.end_time, s.file) for s in once.segments]


def _rep(start, end, file="b.mp3"):
    return {"id": "t", "item": "x", "start": start, "end": end, "file": file}


def _spans(result):
    return [(s.start_time, s.end_time, s.file) for s in result.segments]


def test_replacement_splits_the_segment_it_falls_inside():
    base = _gt((0, 100, "a.mp3"))
    out, log = apply.with_replacements(base, [_rep(40, 60)])
    assert _spans(out) == [(0, 40, "a.mp3"), (40, 60, "b.mp3"), (60, 100, "a.mp3")]
    assert "a.mp3 40.0-60.0" in log[0]


def test_replacement_crossing_two_segments_trims_both():
    base = _gt((0, 50, "a.mp3"), (50, 100, "c.mp3"))
    out, _ = apply.with_replacements(base, [_rep(40, 70)])
    assert _spans(out) == [(0, 40, "a.mp3"), (40, 70, "b.mp3"), (70, 100, "c.mp3")]


def test_replacement_over_a_gap_only_adds():
    base = fill_ground_truth(_gt((0, 10, "a.mp3"), (50, 60, "c.mp3")))
    out, log = apply.with_replacements(base, [_rep(20, 30)])
    assert _spans(out) == [(0, 10, "a.mp3"), (20, 30, "b.mp3"), (50, 60, "c.mp3")]
    assert "antes: lacuna" in log[0]


def test_replacement_absorbs_a_leftover_shorter_than_one_second():
    base = _gt((0, 100, "a.mp3"))
    out, log = apply.with_replacements(base, [_rep(40, 99.9)])
    assert _spans(out) == [(0, 40, "a.mp3"), (40, 100, "b.mp3")]
    assert "limites ajustados" in log[0]


def test_applying_the_same_replacement_twice_changes_nothing():
    base = _gt((0, 100, "a.mp3"))
    once, _ = apply.with_replacements(base, [_rep(40, 60)])
    twice, _ = apply.with_replacements(fill_ground_truth(once), [_rep(40, 60)])
    assert _spans(twice) == _spans(once)


def test_replacement_touching_a_neighbour_of_the_same_track_joins_it():
    base = _gt((0, 40, "b.mp3"), (40, 100, "a.mp3"))
    out, log = apply.with_replacements(base, [_rep(40, 70)])
    assert _spans(out) == [(0, 70, "b.mp3"), (70, 100, "a.mp3")]
    assert "juntado com 0.0-40.0" in log[0]


def test_replacement_between_two_neighbours_of_the_same_track_joins_both():
    base = _gt((0, 40, "b.mp3"), (40, 60, "a.mp3"), (60, 100, "b.mp3"))
    out, _ = apply.with_replacements(base, [_rep(40, 60)])
    assert _spans(out) == [(0, 100, "b.mp3")]


def test_replacement_next_to_a_different_track_does_not_join():
    base = _gt((0, 40, "c.mp3"), (40, 100, "a.mp3"))
    out, _ = apply.with_replacements(base, [_rep(40, 70)])
    assert _spans(out) == [(0, 40, "c.mp3"), (40, 70, "b.mp3"), (70, 100, "a.mp3")]
