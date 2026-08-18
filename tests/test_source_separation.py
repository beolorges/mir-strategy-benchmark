"""Testes da source separation — marcados ossl, skip sem o extra."""

import os

import numpy as np
import pytest

ossl = pytest.mark.skipif(
    not os.environ.get("MIRBENCH_MSS_DIR"),
    reason="MIRBENCH_MSS_DIR não definido (extra ossl não configurado)",
)


@ossl
def test_separate_music_stem_returns_same_length():
    """Stem de música deve ter o mesmo comprimento que o áudio de entrada."""
    from mirbench.preprocessing.source_separation import separate_music_stem

    SR = 16000
    dur = 5.0
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    y = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    music = separate_music_stem(y, SR)

    assert music.shape == y.shape


@ossl
def test_separate_music_stem_raises_without_mss_dir(monkeypatch):
    """Levanta RuntimeError se MIRBENCH_MSS_DIR não estiver definido."""
    monkeypatch.delenv("MIRBENCH_MSS_DIR", raising=False)
    from mirbench.preprocessing.source_separation import separate_music_stem

    SR = 16000
    y = np.zeros(SR, dtype=np.float32)
    with pytest.raises(RuntimeError, match="MIRBENCH_MSS_DIR"):
        separate_music_stem(y, SR)
