"""`build_item_cache`, `load_item_features` e `effective_limit` (o estágio de ~70 min), sem áudio de verdade."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.segmentation_ablation import features
from experiments.segmentation_ablation.features import (
    build_item_cache, cache_file, effective_limit, load_item_features,
)
from mirbench.audio import SR


def seg(end):
    return SimpleNamespace(end_time=end)


class FakeItem:
    def __init__(self, item_id="item-a", ends=(2.0, 5.0)):
        self.item_id, self.video_path = item_id, f"{item_id}.mp4"
        self._ends = ends

    def ground_truth(self):
        return SimpleNamespace(segments=[seg(e) for e in self._ends])


@pytest.fixture
def fake_audio(monkeypatch):
    calls = {"extract": 0, "load": []}
    t = np.arange(6 * SR) / SR
    y = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    def extract(path):
        calls["extract"] += 1
        return f"{path}.wav"

    def load(path, sr=SR, duration=None):
        calls["load"].append(duration)
        return y

    monkeypatch.setattr(features, "extract_audio", extract)
    monkeypatch.setattr(features, "load_waveform", load)
    return calls


def test_build_item_cache_writes_both_parts_then_recomputes_nothing(tmp_path, fake_audio):
    item = FakeItem()
    assert build_item_cache(item, tmp_path) == ["gate", "foote"]
    assert cache_file(tmp_path, "item-a", "gate").exists() and cache_file(tmp_path, "item-a", "foote").exists()
    assert build_item_cache(item, tmp_path) == []
    assert fake_audio["extract"] == 1                       # o segundo chamado nem toca no áudio


def test_build_item_cache_force_recomputes(tmp_path, fake_audio):
    item = FakeItem()
    build_item_cache(item, tmp_path)
    assert build_item_cache(item, tmp_path, force=True) == ["gate", "foote"]
    assert fake_audio["extract"] == 2


def test_build_item_cache_only_the_requested_part(tmp_path, fake_audio):
    assert build_item_cache(FakeItem(), tmp_path, parts=("gate",)) == ["gate"]
    assert cache_file(tmp_path, "item-a", "gate").exists()
    assert not cache_file(tmp_path, "item-a", "foote").exists()


def test_effective_limit_round_trips_through_the_cache(tmp_path, fake_audio):
    build_item_cache(FakeItem(ends=(2.0, 5.0)), tmp_path, limit=1800.0)
    assert fake_audio["load"] == [5.0]                      # recorte pedido ao carregar: o fim do último trecho de GT
    _, limit = load_item_features(tmp_path, "item-a")
    assert limit == 5.0
    build_item_cache(FakeItem("item-b", ends=(2.0, 5.0)), tmp_path, limit=3.0)
    assert load_item_features(tmp_path, "item-b")[1] == 3.0  # min(limite, último fim)


def test_load_item_features_without_foote_needs_only_the_gate_file(tmp_path, fake_audio):
    build_item_cache(FakeItem(), tmp_path, parts=("gate",))
    feats, limit = load_item_features(tmp_path, "item-a", need_foote=False)
    assert limit == 5.0 and feats.sr == SR
    assert feats._chroma is None and feats._mfcc is None and feats._beats is None
    with pytest.raises(FileNotFoundError):
        load_item_features(tmp_path, "item-a", need_foote=True)


def test_load_item_features_with_foote_has_the_foote_arrays(tmp_path, fake_audio):
    build_item_cache(FakeItem(), tmp_path)
    feats, _ = load_item_features(tmp_path, "item-a")
    assert feats._chroma is not None and feats._mfcc is not None and feats._beats is not None


def test_effective_limit_empty_segments_uses_the_limit():
    assert effective_limit([], 100.0) == 100.0


def test_effective_limit_non_positive_last_end_uses_the_limit():
    assert effective_limit([seg(0.0)], 100.0) == 100.0
    assert effective_limit([seg(-3.0)], 100.0) == 100.0


def test_effective_limit_is_the_smaller_of_limit_and_last_end():
    assert effective_limit([seg(10.0), seg(40.0), seg(25.0)], 100.0) == 40.0
    assert effective_limit([seg(10.0), seg(40.0)], 30.0) == 30.0
