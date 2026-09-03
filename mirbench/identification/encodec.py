"""Identificação por embedding acústico via Encodec.

Encodec comprime áudio em vetores contínuos (antes da etapa de quantização,
que os discretiza em códigos) — o objetivo original do modelo é conseguir
reconstruir o áudio a partir desses vetores, então eles capturam
características puramente acústicas, sem noção de "significado". Aqui a
sequência contínua (50 vetores/segundo em 32kHz) é reduzida por média
temporal a um único vetor por trecho, e trechos são comparados por
similaridade de cosseno contra o catálogo de referências.

Tanto o trecho de consulta quanto a referência são truncados a `SNIPPET_SEC`
segundos antes da média — sem isso, um trecho de consulta longo (no dataset,
até ~370s) e uma referência curta (poucos segundos, por natureza) são
tirados de médias em escalas de tempo tão diferentes que a média do trecho
longo colapsa para um "timbre médio da sessão" quase constante, destruindo o
sinal discriminativo (verificado empiricamente: dois trechos de músicas
diferentes de >90s chegavam a >0.99 de similaridade de cosseno entre si).
"""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

import numpy as np

from mirbench.audio import slice_waveform

MODEL_ID = "facebook/encodec_32khz"
UNKNOWN_LABEL = "unknown"
MIN_SEGMENT_SEC = 0.1
SNIPPET_SEC = 60.0

_model_cache: dict[str, object] = {}


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model():
    """Carrega (e cacheia) o modelo e o processor do Encodec 32kHz."""
    if "model" not in _model_cache:
        import torch
        from transformers import AutoProcessor, EncodecModel

        model = EncodecModel.from_pretrained(MODEL_ID)
        model.eval()
        model.to(_device())
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        _model_cache["model"] = model
        _model_cache["processor"] = processor
        _model_cache["torch"] = torch
    return _model_cache["model"], _model_cache["processor"], _model_cache["torch"]


def _embed(y: np.ndarray, sr: int) -> np.ndarray | None:
    """Vetor único (média temporal dos embeddings contínuos do encoder) para
    um waveform mono, ou `None` se curto demais pra gerar sinal."""
    if len(y) < int(MIN_SEGMENT_SEC * sr):
        return None

    y = y[: int(SNIPPET_SEC * sr)]

    model, processor, torch = _load_model()
    target_sr = processor.sampling_rate

    if sr != target_sr:
        import librosa
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=target_sr)

    if len(y) < 1:
        return None

    inputs = processor(raw_audio=y, sampling_rate=target_sr, return_tensors="pt")
    input_values = inputs["input_values"].to(_device())

    with torch.no_grad():
        # Embeddings contínuos, antes da quantização (não os códigos discretos
        # de `model.encode`, que não são diretamente comparáveis por cosseno).
        continuous = model.encoder(input_values)

    # (batch, canais_de_features, tempo) -> média no tempo -> (canais_de_features,)
    vector = continuous.mean(dim=-1).squeeze(0)
    return vector.cpu().numpy().astype(np.float64)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _load_references(references_dir: Path) -> dict[str, np.ndarray]:
    import librosa

    refs: dict[str, np.ndarray] = {}
    for path in sorted(references_dir.iterdir()):
        if not path.is_file():
            continue
        try:
            y, sr = librosa.load(str(path), sr=None, mono=True)
        except Exception:
            continue
        embedding = _embed(y, sr)
        if embedding is not None:
            refs[path.name] = embedding
    return refs


def identify_encodec(
    y: np.ndarray,
    sr: int,
    segments: list[tuple[float, float]],
    references_dir: Path,
) -> list[tuple[str, float]]:
    """
    Reconhece cada trecho de `segments` por similaridade de cosseno entre o
    embedding acústico do Encodec (média temporal dos vetores contínuos do
    encoder) do trecho e o de cada referência do catálogo. Devolve
    `(rótulo, confidence)` por trecho, na mesma ordem recebida — a confidence
    é o próprio valor de cosseno do candidato escolhido.
    """
    references_dir = Path(references_dir)
    refs = _load_references(references_dir)
    tqdm.write(f"Current references_dir {references_dir}")

    predictions: list[tuple[str, float]] = []
    for start, end in tqdm(segments):
        seg = slice_waveform(y, sr, start, end)
        seg_embedding = _embed(seg, sr) if refs else None

        if seg_embedding is None or not refs:
            predictions.append((UNKNOWN_LABEL, 0.0))
            continue

        scores = {name: _cosine(seg_embedding, ref_emb) for name, ref_emb in refs.items()}
        best = max(scores, key=scores.__getitem__)
        predictions.append((best, scores[best]))

    return predictions
