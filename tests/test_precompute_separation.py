"""Testes do subcomando precompute-separation e da lógica de stem pré-computado.

Tests sem ossl rodam sempre (stem_path, lógica de carregamento com mock).
Tests marcados ossl são pulados sem MIRBENCH_MSS_DIR.
"""

import os
import sys

import numpy as np
import pytest
import soundfile as sf

from mirbench.cli.main import main
from mirbench.preprocessing.source_separation import stem_path

ossl = pytest.mark.skipif(
    not os.environ.get("MIRBENCH_MSS_DIR"),
    reason="MIRBENCH_MSS_DIR não definido (extra ossl não configurado)",
)

SR = 16_000


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["mirbench", *argv])
    main()


def _sine(freq, sec, sr=SR, amp=0.5):
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _fake_identifier(y, sr, times, refs, **kw):
    return [("track_0001.wav", None) for _ in times]


# ── stem_path ─────────────────────────────────────────────────────────────────

def test_stem_path_returns_expected_path(tmp_path):
    p = stem_path(tmp_path, "cinematic")
    assert p == tmp_path / "stems" / "music_cinematic.wav"


def test_stem_path_does_not_create_directories(tmp_path):
    stem_path(tmp_path / "nonexistent", "cinematic")
    assert not (tmp_path / "nonexistent").exists()


# ── identify_item: stem pré-computado vs. on-the-fly ─────────────────────────

@ossl
def test_identify_item_uses_precomputed_stem_when_available(dataset_root, monkeypatch):
    """Com stem pré-computado, identify_item carrega o stem sem chamar separate_music_stem."""
    import mirbench.preprocessing.source_separation as sep_mod
    from mirbench.identification import IDENTIFIERS

    sep_calls = []
    monkeypatch.setattr(sep_mod, "separate_music_stem", lambda y, sr: (sep_calls.append(1), y)[1])
    monkeypatch.setitem(IDENTIFIERS, "chroma", _fake_identifier)

    from mirbench.benchmark.identification import identify_item
    from mirbench.dataset import load_dataset

    items = load_dataset(dataset_root)
    item_a = next(i for i in items if i.item_id == "item-a")

    precomputed = stem_path(item_a.video_path.parent, "cinematic")
    precomputed.parent.mkdir(parents=True, exist_ok=True)
    sf.write(precomputed, _sine(440.0, 10.0), SR)

    identify_item(item_a, "chroma", source_separation="cinematic")

    assert sep_calls == [], "separate_music_stem não deve ser chamado quando stem existe"


@ossl
def test_identify_item_falls_back_to_on_the_fly_without_stem(dataset_root, monkeypatch):
    """Sem stem pré-computado, identify_item chama separate_music_stem."""
    import mirbench.preprocessing.source_separation as sep_mod
    from mirbench.identification import IDENTIFIERS

    sep_calls = []
    monkeypatch.setattr(sep_mod, "separate_music_stem", lambda y, sr: (sep_calls.append(1), y)[1])
    monkeypatch.setitem(IDENTIFIERS, "chroma", _fake_identifier)

    from mirbench.benchmark.identification import identify_item
    from mirbench.dataset import load_dataset

    items = load_dataset(dataset_root)
    item_a = next(i for i in items if i.item_id == "item-a")

    # Garantir que o stem não existe
    s = stem_path(item_a.video_path.parent, "cinematic")
    if s.exists():
        s.unlink()

    identify_item(item_a, "chroma", source_separation="cinematic")

    assert sep_calls, "separate_music_stem deve ser chamado quando stem não existe"


# ── CLI precompute-separation ─────────────────────────────────────────────────

@ossl
def test_cli_precompute_separation_creates_stem_files(dataset_root, monkeypatch):
    """precompute-separation cria music_cinematic.wav para cada item do dataset."""
    import mirbench.preprocessing.source_separation as sep_mod

    sep_calls = []
    monkeypatch.setattr(sep_mod, "separate_music_stem", lambda y, sr: (sep_calls.append(1), y)[1])
    monkeypatch.setenv("MIRBENCH_MSS_DIR", "dummy")

    _run(monkeypatch, ["precompute-separation", "--dataset", str(dataset_root)])

    for item_id in ("item-a", "item-b"):
        s = stem_path(dataset_root / "items" / item_id, "cinematic")
        assert s.exists(), f"stem não criado para {item_id}"
    assert len(sep_calls) == 2


@ossl
def test_cli_precompute_separation_skips_existing(dataset_root, monkeypatch):
    """Sem --force, itens com stem já existente são pulados."""
    import mirbench.preprocessing.source_separation as sep_mod

    sep_calls = []
    monkeypatch.setattr(sep_mod, "separate_music_stem", lambda y, sr: (sep_calls.append(1), y)[1])
    monkeypatch.setenv("MIRBENCH_MSS_DIR", "dummy")

    s = stem_path(dataset_root / "items" / "item-a", "cinematic")
    s.parent.mkdir(parents=True, exist_ok=True)
    sf.write(s, np.zeros(SR, dtype=np.float32), SR)

    _run(monkeypatch, ["precompute-separation", "--dataset", str(dataset_root)])

    assert len(sep_calls) == 1, "só item-b deveria ter sido processado"


@ossl
def test_cli_precompute_separation_force_recomputes(dataset_root, monkeypatch):
    """Com --force, todos os itens são recomputados mesmo com stem existente."""
    import mirbench.preprocessing.source_separation as sep_mod

    sep_calls = []
    monkeypatch.setattr(sep_mod, "separate_music_stem", lambda y, sr: (sep_calls.append(1), y)[1])
    monkeypatch.setenv("MIRBENCH_MSS_DIR", "dummy")

    s = stem_path(dataset_root / "items" / "item-a", "cinematic")
    s.parent.mkdir(parents=True, exist_ok=True)
    sf.write(s, np.zeros(SR, dtype=np.float32), SR)

    _run(monkeypatch, ["precompute-separation", "--dataset", str(dataset_root), "--force"])

    assert len(sep_calls) == 2
