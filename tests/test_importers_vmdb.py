import json

import pytest

from mirbench.dataset import load_dataset, load_item
from mirbench.importers.vmdb import import_vmdb


@pytest.fixture
def vmdb_root(tmp_path):
    """Um recorte mínimo do layout tcc/vmdb/dataset."""
    root = tmp_path / "vmdb"
    (root / "video" / "dkc").mkdir(parents=True)
    (root / "video" / "dkc" / "dkc_gameplay.mp4").write_bytes(b"fake video")

    audio_dir = root / "audio" / "dkc"
    audio_dir.mkdir(parents=True)
    (audio_dir / "dkc_audio_0001.mp3").write_bytes(b"fake audio 1")
    (audio_dir / "dkc_audio_0002.mp3").write_bytes(b"fake audio 2")

    (root / "validated").mkdir(parents=True)
    baseline = [{
        "game_slug": "dkc",
        "video_file": "dkc_gameplay.mp4",
        "audio_list": [
            {"file": "dkc_audio_0001.mp3", "start_time": 1.75, "end_time": 33.92,
             "duration": 32.17},
            {"file": "dkc_audio_0002.mp3", "start_time": 33.92, "end_time": 50.8,
             "duration": 16.88},
        ],
    }]
    (root / "validated" / "baseline_dkc.json").write_text(json.dumps(baseline))

    # Um jogo sem ground truth validado — não deve virar item.
    (root / "video" / "no-gt").mkdir(parents=True)
    (root / "video" / "no-gt" / "no-gt_gameplay.mp4").write_bytes(b"x")
    (root / "audio" / "no-gt").mkdir(parents=True)

    return root


def test_import_creates_expected_layout(vmdb_root, tmp_path):
    dest = tmp_path / "dataset"
    import_vmdb(vmdb_root, dest, mode="copy")

    items = load_dataset(dest)
    assert [i.item_id for i in items] == ["dkc"]


def test_import_only_includes_slugs_with_ground_truth(vmdb_root, tmp_path):
    dest = tmp_path / "dataset"
    import_vmdb(vmdb_root, dest, mode="copy")
    assert not (dest / "items" / "no-gt").exists()


def test_import_maps_ground_truth_schema(vmdb_root, tmp_path):
    dest = tmp_path / "dataset"
    import_vmdb(vmdb_root, dest, mode="copy")

    item = load_item(dest, "dkc")
    gt = item.ground_truth()
    assert gt.item_id == "dkc"
    assert gt.video_file == "video.mp4"
    assert gt.segments[0].file == "dkc_audio_0001.mp3"
    assert gt.segments[0].start_time == 1.75
    assert gt.segments[0].end_time == 33.92


def test_import_copies_video_and_references(vmdb_root, tmp_path):
    dest = tmp_path / "dataset"
    import_vmdb(vmdb_root, dest, mode="copy")

    item = load_item(dest, "dkc")
    assert item.video_path.read_bytes() == b"fake video"
    assert [p.name for p in item.reference_files()] == [
        "dkc_audio_0001.mp3", "dkc_audio_0002.mp3",
    ]


def test_import_link_mode_does_not_duplicate_bytes(vmdb_root, tmp_path):
    dest = tmp_path / "dataset"
    import_vmdb(vmdb_root, dest, mode="link")

    item = load_item(dest, "dkc")
    assert item.video_path.read_bytes() == b"fake video"
    # symlink ou hardlink — não é uma cópia solta e independente
    assert item.video_path.is_symlink() or item.video_path.stat().st_nlink > 1


def test_import_filters_by_slug(vmdb_root, tmp_path):
    (vmdb_root / "video" / "other").mkdir(parents=True)
    (vmdb_root / "video" / "other" / "other_gameplay.mp4").write_bytes(b"x")
    (vmdb_root / "audio" / "other").mkdir(parents=True)
    (vmdb_root / "audio" / "other" / "other_audio_0001.mp3").write_bytes(b"x")
    (vmdb_root / "validated" / "baseline_other.json").write_text(json.dumps([{
        "game_slug": "other", "video_file": "other_gameplay.mp4",
        "audio_list": [{"file": "other_audio_0001.mp3", "start_time": 0.0,
                         "end_time": 5.0, "duration": 5.0}],
    }]))

    dest = tmp_path / "dataset"
    import_vmdb(vmdb_root, dest, mode="copy", slugs=["dkc"])

    assert [i.item_id for i in load_dataset(dest)] == ["dkc"]


def test_import_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        import_vmdb(tmp_path / "nope", tmp_path / "dataset", mode="copy")
