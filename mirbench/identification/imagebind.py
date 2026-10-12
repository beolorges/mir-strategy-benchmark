"""Identificação por embedding semântico via ImageBind.

ImageBind projeta várias modalidades (áudio, imagem, texto, ...) num mesmo
espaço vetorial, treinado para que conteúdo relacionado fique próximo nesse
espaço — ao contrário do Encodec (autoencoder, treinado só pra reconstrução,
sem garantia de que proximidade no espaço latente signifique similaridade
semântica). Aqui só a modalidade de áudio é usada, comparando dois áudios por
similaridade de cosseno entre seus embeddings.

A própria função de carregamento de áudio do ImageBind já lida bem com áudio
longo: amostra 3 clipes de 2s distribuídos ao longo de toda a duração (não só
do início), então — diferente do Encodec — não é preciso truncar o trecho de
consulta manualmente.

Requer o pacote `imagebind` instalado separadamente (extra `imagebind`; ver
README.md — inclui notas sobre dois ajustes que não estão declarados nas
dependências do próprio ImageBind: `setuptools<81` e o patch de carregamento
de áudio descrito em `_patch_torchaudio_load`).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from mirbench.audio import slice_waveform, write_wav

UNKNOWN_LABEL = "unknown"
MIN_SEGMENT_SEC = 0.1

_model_cache: dict[str, object] = {}
_patched = False


def _patch_torchaudio_load() -> None:
    """
    `imagebind.data` chama `torchaudio.load(path)` pra ler os WAVs que a gente
    mesmo escreve. Nas versões atuais do torchaudio isso delega pro backend
    `torchcodec`, que por sua vez exige as bibliotecas nativas do FFmpeg (não
    só o executável) numa versão específica (testado: só reconhece FFmpeg
    4-6; o FFmpeg 8 já instalado neste projeto não é aceito) — sem isso,
    `torchaudio.load` levanta `RuntimeError`. Como os arquivos que passamos
    são sempre WAV simples gravados por nós mesmos (`mirbench.audio.write_wav`,
    via `soundfile`), é mais simples e mais robusto substituir só essa função
    por uma versão baseada em `soundfile` do que tentar instalar/alinhar as
    bibliotecas nativas do FFmpeg.
    """
    global _patched
    if _patched:
        return

    import torch
    import torchaudio
    import soundfile as sf

    def _load_via_soundfile(path, *args, **kwargs):
        data_, sr = sf.read(str(path), always_2d=True, dtype="float32")
        waveform = torch.from_numpy(data_.T.copy())  # (canais, amostras)
        return waveform, sr

    torchaudio.load = _load_via_soundfile
    _patched = True


def _device():
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _load_model():
    """Carrega (e cacheia) o modelo ImageBind (checkpoint único, `huge`)."""
    if "model" not in _model_cache:
        import torch
        from imagebind.models import imagebind_model

        device = _device()
        # Memória: o upstream constrói o modelo (~4,8 GB) na CPU e lê o checkpoint (~4,5 GB) para a CPU antes de
        # copiar para a GPU — em máquinas com pouca RAM/paginação isso estoura a memória comprometida. Aqui o
        # modelo nasce direto no dispositivo e o checkpoint é mapeado em disco (mmap), sem cópia inteira na RAM.
        original_load = torch.load

        def _mmap_load(*args, **kwargs):
            kwargs.setdefault("mmap", True)
            return original_load(*args, **kwargs)

        torch.load = _mmap_load
        try:
            with torch.device(device):
                model = imagebind_model.imagebind_huge(pretrained=True)
        finally:
            torch.load = original_load
        model.eval()
        _model_cache["model"] = model.to(device)
    return _model_cache["model"]


def _embed_files(paths: list[str]) -> np.ndarray:
    """Embeddings de áudio (um por arquivo) via ImageBind, na ordem de `paths`."""
    import torch
    from imagebind import data
    from imagebind.models.imagebind_model import ModalityType

    _patch_torchaudio_load()
    model = _load_model()
    device = _device()

    inputs = {ModalityType.AUDIO: data.load_and_transform_audio_data(paths, device)}
    with torch.no_grad():
        embeddings = model(inputs)

    return embeddings[ModalityType.AUDIO].cpu().numpy().astype(np.float64)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _load_references(references_dir: Path, scratch: Path) -> dict[str, np.ndarray]:
    paths = [p for p in sorted(references_dir.iterdir()) if p.is_file()]
    if not paths:
        return {}
    embeddings = _embed_files([str(p) for p in paths])
    return {p.name: emb for p, emb in zip(paths, embeddings)}


def identify_imagebind(
    y: np.ndarray,
    sr: int,
    segments: list[tuple[float, float]],
    references_dir: Path,
) -> list[tuple[str, float]]:
    """
    Reconhece cada trecho de `segments` por similaridade de cosseno entre o
    embedding semântico do ImageBind do trecho e o de cada referência do
    catálogo. Devolve `(rótulo, confidence)` por trecho, na mesma ordem
    recebida — a confidence é o próprio valor de cosseno do candidato
    escolhido.
    """
    references_dir = Path(references_dir)

    with tempfile.TemporaryDirectory(prefix="mirbench_imagebind_") as scratch_str:
        scratch = Path(scratch_str)
        refs = _load_references(references_dir, scratch)

        predictions: list[tuple[str, float]] = []
        segment_paths: list[Path] = []
        valid_indices: list[int] = []

        for i, (start, end) in enumerate(segments):
            seg = slice_waveform(y, sr, start, end)
            if len(seg) < int(MIN_SEGMENT_SEC * sr) or not refs:
                predictions.append((UNKNOWN_LABEL, 0.0))
                continue
            seg_path = write_wav(seg, sr, scratch / f"segment_{i:04d}.wav")
            segment_paths.append(seg_path)
            valid_indices.append(i)
            predictions.append((UNKNOWN_LABEL, 0.0))  # placeholder, preenchido abaixo

        if segment_paths:
            seg_embeddings = _embed_files([str(p) for p in segment_paths])
            for idx, seg_embedding in zip(valid_indices, seg_embeddings):
                scores = {name: _cosine(seg_embedding, ref_emb) for name, ref_emb in refs.items()}
                best = max(scores, key=scores.__getitem__)
                predictions[idx] = (best, scores[best])

    return predictions
