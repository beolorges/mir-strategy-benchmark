import importlib.util

import numpy as np
import pytest

from mirbench.identification import IDENTIFIERS
from mirbench.identification.dejavu_tuned import V2M_TUNING, identify_dejavu_tuned

dejavu_installed = importlib.util.find_spec("dejavu") is not None


def test_registered_under_dejavu_tuned():
    assert IDENTIFIERS["dejavu_tuned"] is identify_dejavu_tuned


def test_v2m_tuning_values():
    assert V2M_TUNING == {
        "DEFAULT_FAN_VALUE": 10,
        "DEFAULT_AMP_MIN": 7,
        "PEAK_NEIGHBORHOOD_SIZE": 7,
    }


def test_identify_dejavu_exposes_settings_overrides_param():
    from mirbench.identification.dejavu import identify_dejavu

    assert "settings_overrides" in identify_dejavu.__code__.co_varnames


@pytest.mark.skipif(not dejavu_installed, reason="pacote dejavu não instalado")
def test_apply_settings_overrides_patches_settings_and_fingerprint_defaults():
    import dejavu.config.settings as s
    import dejavu.logic.fingerprint as fp

    from mirbench.identification.dejavu import _apply_settings_overrides

    saved = {k: getattr(s, k) for k in V2M_TUNING}
    saved_fp = {k: getattr(fp, k) for k in V2M_TUNING if hasattr(fp, k)}
    saved_defaults = fp.fingerprint.__defaults__
    try:
        _apply_settings_overrides(V2M_TUNING)

        assert s.DEFAULT_FAN_VALUE == 10
        assert s.DEFAULT_AMP_MIN == 7
        assert s.PEAK_NEIGHBORHOOD_SIZE == 7
        assert fp.PEAK_NEIGHBORHOOD_SIZE == 7
        # fan_value / amp_min are function-default params — must be rebound
        assert 10 in fp.fingerprint.__defaults__
        assert 7 in fp.fingerprint.__defaults__
    finally:
        for k, v in saved.items():
            setattr(s, k, v)
        for k, v in saved_fp.items():
            setattr(fp, k, v)
        fp.fingerprint.__defaults__ = saved_defaults


@pytest.mark.skipif(not dejavu_installed, reason="pacote dejavu não instalado")
def test_baseline_dejavu_import_does_not_mutate_settings():
    import dejavu.config.settings as s

    import mirbench.identification.dejavu  # noqa: F401

    # defaults do Dejavu, não os ajustados
    assert (s.DEFAULT_FAN_VALUE, s.DEFAULT_AMP_MIN, s.PEAK_NEIGHBORHOOD_SIZE) != (10, 7, 7)


@pytest.mark.docker
@pytest.mark.skipif(not dejavu_installed, reason="pacote dejavu não instalado")
def test_tuned_identifies_each_segment_against_its_source_track(tmp_path):
    import soundfile as sf

    from tests.conftest import has_dejavu_db

    if not has_dejavu_db():
        pytest.skip("MySQL do Dejavu não está acessível")

    sr = 44100

    def rich(freqs, seconds, seed):
        t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False)
        y = sum(0.3 * np.sin(2 * np.pi * f * t) for f in freqs)
        y = y + 0.05 * np.random.RandomState(seed).randn(len(t))
        return (y / np.max(np.abs(y))).astype(np.float32)

    refs = tmp_path / "references"
    refs.mkdir()
    a = rich([220.0, 440.0, 660.0], 8.0, 0)
    b = rich([330.0, 550.0], 8.0, 1)
    sf.write(refs / "track_a.wav", a, sr)
    sf.write(refs / "track_b.wav", b, sr)
    video = np.concatenate([a[: 3 * sr], b[: 3 * sr]])

    preds = identify_dejavu_tuned(video, sr, [(0.0, 3.0), (3.0, 6.0)], refs)
    assert [label for label, _ in preds] == ["track_a.wav", "track_b.wav"]
