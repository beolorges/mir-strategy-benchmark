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


# ── robustez da ponte com o extraction.py dos autores ────────────────────────

def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_missing_embeddings_lists_tracks_without_npy(tmp_path):
    refs = tmp_path / "refs"
    cache = refs / ".nmfp_cache"
    for name in ("a.mp3", "b.mp3", "c.wav", ".hidden", "old.npy"):
        _touch(refs / name)
    _touch(cache / "a.npy")
    assert nmfp._missing_embeddings(refs, cache) == ["b.mp3", "c.wav"]


def test_missing_embeddings_empty_when_cache_is_complete(tmp_path):
    refs = tmp_path / "refs"
    _touch(refs / "a.mp3")
    _touch(refs / ".nmfp_cache" / "a.npy")
    assert nmfp._missing_embeddings(refs, refs / ".nmfp_cache") == []


def test_collect_single_file_output_moves_sibling_npy_into_the_directory(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    sibling = _touch(tmp_path / "out.npy")
    nmfp._collect_single_file_output(out, "0.npy")
    assert (out / "0.npy").exists() and not sibling.exists()


def test_collect_single_file_output_handles_hidden_cache_dir_name(tmp_path):
    cache = tmp_path / ".nmfp_cache"
    cache.mkdir()
    sibling = _touch(tmp_path / ".nmfp_cache.npy")
    nmfp._collect_single_file_output(cache, "solo.npy")
    assert (cache / "solo.npy").exists() and not sibling.exists()


def test_collect_single_file_output_does_nothing_if_directory_already_has_npy(tmp_path):
    out = tmp_path / "out"
    _touch(out / "0.npy")
    sibling = _touch(tmp_path / "out.npy")
    nmfp._collect_single_file_output(out, "0.npy")
    assert sibling.exists()


def test_require_embeddings_raises_with_counts_and_stderr(tmp_path):
    out = tmp_path / "out"
    _touch(out / "0.npy")
    with pytest.raises(RuntimeError) as exc:
        nmfp._require_embeddings(out, ["0.npy", "1.npy", "2.npy"], "onednn half error")
    message = str(exc.value)
    assert "1 de 3" in message and "onednn half error" in message


def test_require_embeddings_passes_when_all_present(tmp_path):
    out = tmp_path / "out"
    _touch(out / "0.npy")
    _touch(out / "1.npy")
    nmfp._require_embeddings(out, ["0.npy", "1.npy"], "")
