"""Identificação por fingerprinting acústico via Dejavu (worldveil/dejavu).

Cada trecho recebido é recortado do waveform do vídeo, gravado como WAV
temporário, e reconhecido contra um catálogo de referências fingerprintado sob
demanda. O banco é limpo antes do catálogo de cada item, para não misturar
faixas de itens diferentes na mesma consulta.

Requer um MySQL acessível — ver `docker-compose.yml` — e o pacote `dejavu`
instalado separadamente (ver README.md e o comentário em pyproject.toml sobre
por que ele não é uma dependência normal).

O hash do Dejavu é derivado de posições de bin de frequência num espectrograma
de `NFFT` fixo (`dejavu.config.settings.DEFAULT_WINDOW_SIZE`) — a mesma nota
cai em bins diferentes dependendo da taxa de amostragem em que o áudio é
fingerprintado. As referências são fingerprintadas na taxa nativa de cada
arquivo (tipicamente 44100 Hz para os MP3s do catálogo); a consulta recortada
do vídeo, se gravada nos 16000 Hz que `mirbench.audio` usa para os outros
métodos, produz hashes que quase nunca colidem com os do catálogo — verificado
empiricamente: <1% de sobreposição de hashes contra a mesma faixa sem ruído
nenhum, mesmo casando exatamente o trecho fingerprintado. Por isso o clipe é
reamostrado para `DEFAULT_FS` antes de gravar o WAV de consulta.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from tqdm import tqdm

import numpy as np

from mirbench.audio import slice_waveform, write_wav

UNKNOWN_LABEL = "unknown"


def default_config() -> dict:
    """Config de conexão, lida de variáveis de ambiente a cada chamada."""
    return {
        "database": {
            "host": os.environ.get("MIRBENCH_DB_HOST", "127.0.0.1"),
            "port": int(os.environ.get("MIRBENCH_DB_HOST_PORT", "3307")),
            "user": os.environ.get("MIRBENCH_DB_USER", "root"),
            "password": os.environ.get("MIRBENCH_DB_PASSWORD", "dejavu"),
            "database": os.environ.get("MIRBENCH_DB_NAME", "dejavu"),
        },
        "database_type": "mysql",
    }


def _stem_to_filename(references_dir: Path) -> dict[str, str]:
    """Dejavu identifica faixas pelo nome do arquivo sem extensão (`song_name`)."""
    return {p.stem: p.name for p in sorted(references_dir.iterdir()) if p.is_file()}


def _fingerprint_catalog(djv, references_dir: Path):
    """
    Limpa o banco e fingerprinta o catálogo, devolvendo a instância a usar dali
    em diante.

    `Dejavu.db.empty()` limpa as tabelas mas não invalida o cache
    `songhashes_set` que a instância carregou no `__init__` — sem recriar o
    objeto, `fingerprint_directory` acha que as faixas já estão fingerprintadas
    (hash de conteúdo idêntico ao de uma chamada anterior) e não insere nada
    no banco recém-esvaziado.

    `nprocesses=1`: o paralelismo padrão do Dejavu (um processo por núcleo)
    faz cada worker alocar seu próprio espectrograma simultaneamente; em
    catálogos com faixas longas isso já estourou memória em teste real
    (RAM disponível na máquina de desenvolvimento), silenciosamente pulando
    faixas do fingerprint. Serial é mais lento mas não perde faixas.
    """
    from dejavu import Dejavu

    djv.db.empty()
    djv = Dejavu(djv.config)

    extensions = sorted({p.suffix for p in references_dir.iterdir() if p.is_file() and p.suffix})
    if extensions:
        djv.fingerprint_directory(str(references_dir), extensions, nprocesses=1)
    return djv


def _apply_settings_overrides(overrides: dict[str, int]) -> None:
    """Sobrescreve constantes de fingerprint do Dejavu em tempo de execução.

    `dejavu.config.settings` é onde os defaults moram, mas `dejavu.logic.fingerprint`
    faz `from ...settings import DEFAULT_FAN_VALUE, DEFAULT_AMP_MIN, PEAK_NEIGHBORHOOD_SIZE`
    no import — `DEFAULT_FAN_VALUE` e `DEFAULT_AMP_MIN` viram valores default dos
    parâmetros `fan_value` / `amp_min` da função `fingerprint`, capturados nesse
    momento. Patchar só `settings` (ou até os globais do módulo `fingerprint`) não
    muda esses defaults já capturados — é preciso reconstruir `fingerprint.__defaults__`.
    `PEAK_NEIGHBORHOOD_SIZE` é lido como global do módulo dentro de `get_2D_peaks`,
    então patchar o global basta pra ele.
    """
    import inspect

    import dejavu.config.settings as _settings
    import dejavu.logic.fingerprint as _fp

    for name, value in overrides.items():
        setattr(_settings, name, value)
        if hasattr(_fp, name):
            setattr(_fp, name, value)

    name_map = {"DEFAULT_FAN_VALUE": "fan_value", "DEFAULT_AMP_MIN": "amp_min"}
    wanted = {name_map[k]: v for k, v in overrides.items() if k in name_map}
    if wanted:
        params = [
            p for p in inspect.signature(_fp.fingerprint).parameters.values()
            if p.default is not inspect.Parameter.empty
        ]
        _fp.fingerprint.__defaults__ = tuple(
            wanted.get(p.name, p.default) for p in params
        )
        effective = dict(zip([p.name for p in params], _fp.fingerprint.__defaults__))
        for pname, pval in wanted.items():
            if effective.get(pname) != pval:
                raise RuntimeError(
                    f"não consegui ajustar dejavu.fingerprint.{pname}={pval} "
                    f"(assinatura do Dejavu mudou?): {effective}"
                )


def identify_dejavu(
    y: np.ndarray,
    sr: int,
    segments: list[tuple[float, float]],
    references_dir: Path,
    config: dict | None = None,
    settings_overrides: dict[str, int] | None = None,
) -> list[tuple[str, float]]:
    """
    Fingerprinta `references_dir` e reconhece cada trecho de `segments` contra
    esse catálogo. Devolve um par `(rótulo, confidence)` por trecho, na mesma
    ordem recebida — nunca reordena, nunca funde, nunca descarta um trecho.

    `confidence` é o `input_confidence` do próprio Dejavu: a fração dos hashes
    do trecho consultado que bateram com a faixa escolhida
    (`hashes_matched_in_input / input_total_hashes`, em [0, 1]). Um trecho sem
    nenhum hash casado devolve `("unknown", 0.0)`.

    `settings_overrides`, se dado, ajusta as constantes de fingerprint do Dejavu
    (ex.: `DEFAULT_FAN_VALUE`, `DEFAULT_AMP_MIN`, `PEAK_NEIGHBORHOOD_SIZE`) antes
    de fingerprintar — ver `_apply_settings_overrides`. Sem ele, o comportamento
    é o default do Dejavu.
    """
    import librosa
    from dejavu import Dejavu
    from dejavu.config.settings import DEFAULT_FS
    from dejavu.logic.recognizer.file_recognizer import FileRecognizer

    if settings_overrides:
        _apply_settings_overrides(settings_overrides)

    tqdm.write(f"Default SR in identify dejavu is {sr}")

    references_dir = Path(references_dir)
    stems = _stem_to_filename(references_dir)
    tqdm.write(f"Current references_dir {references_dir}")

    djv = Dejavu(config or default_config())
    djv = _fingerprint_catalog(djv, references_dir)

    predictions: list[tuple[str, float]] = []
    with tempfile.TemporaryDirectory(prefix="mirbench_dejavu_") as scratch:
        for i, (start, end) in tqdm(enumerate(segments), total=len(segments)):
            clip = slice_waveform(y, sr, start, end)
            if sr != DEFAULT_FS:
                clip = librosa.resample(clip.astype(np.float32), orig_sr=sr, target_sr=DEFAULT_FS)
            clip_path = write_wav(clip, DEFAULT_FS, Path(scratch) / f"segment_{i:04d}.wav")

            result = djv.recognize(FileRecognizer, str(clip_path))
            clip_path.unlink(missing_ok=True)  # já consumido; não acumular WAVs no scratch
            matches = result.get("results", [])

            if len(matches) > 0:
                best = matches[0]
                song_name = best["song_name"]
                if isinstance(song_name, bytes):
                    song_name = song_name.decode("utf-8")
                label = stems.get(song_name, song_name)
                confidence = float(best.get("fingerprinted_confidence", 0.0))
                predictions.append((label, confidence))
            else:
                predictions.append((UNKNOWN_LABEL, 0.0))

    return predictions
