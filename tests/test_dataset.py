import pytest

from mirbench.dataset import load_dataset, load_item


def test_load_dataset_discovers_items(dataset_root):
    items = load_dataset(dataset_root)
    assert [i.item_id for i in items] == ["item-a", "item-b"]


def test_load_dataset_filters_by_id(dataset_root):
    items = load_dataset(dataset_root, item_ids=["item-b"])
    assert [i.item_id for i in items] == ["item-b"]


def test_load_dataset_unknown_id_raises(dataset_root):
    with pytest.raises(ValueError, match="item-z"):
        load_dataset(dataset_root, item_ids=["item-z"])


def test_item_exposes_paths(dataset_root):
    item = load_item(dataset_root, "item-a")
    assert item.video_path.name == "video.mp4"
    assert item.references_dir.is_dir()
    assert item.ground_truth_path.exists()


def test_item_lists_reference_files(dataset_root):
    item = load_item(dataset_root, "item-a")
    assert [p.name for p in item.reference_files()] == ["track_0001.wav", "track_0002.wav"]


def test_item_loads_ground_truth(dataset_root):
    item = load_item(dataset_root, "item-a")
    gt = item.ground_truth()
    assert gt.item_id == "item-a"
    assert gt.segments[0].file == "track_0001.wav"


def test_load_dataset_accepts_items_dir_directly(dataset_root):
    """Aponta para dataset/items/ em vez de dataset/ e funciona igual."""
    items = load_dataset(dataset_root / "items")
    assert [i.item_id for i in items] == ["item-a", "item-b"]


def test_load_dataset_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nao-existe")
