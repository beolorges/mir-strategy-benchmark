from pathlib import Path

import pytest

from mirbench.identification import nmfp

ENV_VARS = (nmfp.ENV_PYTHON, nmfp.ENV_CONFIG, nmfp.ENV_EXTRACTION)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_settings_error_lists_every_missing_variable():
    with pytest.raises(RuntimeError) as exc:
        nmfp.load_settings()
    message = str(exc.value)
    for name in ENV_VARS:
        assert name in message


def test_settings_error_lists_only_the_missing_ones(monkeypatch):
    monkeypatch.setenv(nmfp.ENV_PYTHON, "/opt/afp/bin/python")
    with pytest.raises(RuntimeError) as exc:
        nmfp.load_settings()
    message = str(exc.value)
    assert nmfp.ENV_CONFIG in message and nmfp.ENV_EXTRACTION in message
    assert nmfp.ENV_PYTHON not in message


def test_settings_reads_environment(monkeypatch):
    monkeypatch.setenv(nmfp.ENV_PYTHON, "/opt/afp/bin/python")
    monkeypatch.setenv(nmfp.ENV_CONFIG, "/models/config.yaml")
    monkeypatch.setenv(nmfp.ENV_EXTRACTION, "/src/neural-music-fp/extraction.py")
    settings = nmfp.load_settings()
    assert settings.python == "/opt/afp/bin/python"
    assert settings.config == Path("/models/config.yaml")
    assert settings.extraction == Path("/src/neural-music-fp/extraction.py")


def test_no_machine_specific_paths_left_in_module():
    source = Path(nmfp.__file__).read_text(encoding="utf-8")
    assert "/home/felipe" not in source and "/media/felipe" not in source
