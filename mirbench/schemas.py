"""Contratos de I/O das duas entradas do CLI.

O ponto central deste módulo é `label_segments`: a identificação **acrescenta os
campos `file` e `confidence`, e nada mais**. Os tempos que entram são exatamente os
que saem — o rótulo é casado por índice com o segmento, e não há caminho de código
capaz de mexer numa fronteira.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Segment(BaseModel):
    """Um trecho de música, só com tempo."""

    model_config = ConfigDict(frozen=True)

    start_time: float
    end_time: float
    duration: float = Field(default=None)  # type: ignore[assignment]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.end_time <= self.start_time:
            raise ValueError(
                f"end_time deve ser maior que start_time "
                f"({self.start_time} → {self.end_time})"
            )
        if self.duration is None:
            object.__setattr__(self, "duration", self.end_time - self.start_time)
        return self


class LabeledSegment(Segment):
    """Um trecho de música com a faixa de referência atribuída.

    `confidence` é a confiança que o método de identificação atribuiu ao
    próprio palpite — escala e definição variam por método (ex.: fração de
    hashes casados no Dejavu, correlação de Pearson no croma). `None` quando
    o método não produz uma medida de confiança.
    """

    file: str
    confidence: float | None = None


class _Result(BaseModel):
    item_id: str
    video_file: str
    method: str

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.model_dump(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return out


class SegmentationResult(_Result):
    """Saída da entrada 1: trocas de música, sem rótulo."""

    segments: list[Segment]


class IdentificationResult(_Result):
    """Saída da entrada 2: os mesmos trechos, agora com `file`."""

    segments: list[LabeledSegment]


Prediction = tuple[str, "float | None"]


def label_segments(
    segmentation: SegmentationResult,
    predictions: list[str | Prediction],
    method: str,
) -> IdentificationResult:
    """
    Casa `predictions[i]` com `segmentation.segments[i]` e devolve o resultado
    rotulado. Cada previsão é um rótulo (`str`) ou um par `(rótulo, confidence)`
    — um `str` puro vira `confidence=None`.

    Os campos de tempo são copiados verbatim do segmento original: nenhum
    arredondamento, reordenação, mesclagem ou descarte acontece aqui.
    """
    if len(predictions) != len(segmentation.segments):
        raise ValueError(
            f"esperado uma previsão por segmento: {len(segmentation.segments)} "
            f"segmento(s), {len(predictions)} previsão(ões)"
        )

    labeled_segments: list[LabeledSegment] = []
    for segment, prediction in zip(segmentation.segments, predictions):
        if isinstance(prediction, str):
            label, confidence = prediction, None
        else:
            label, confidence = prediction
        labeled_segments.append(
            LabeledSegment(**segment.model_dump(), file=label, confidence=confidence)
        )

    return IdentificationResult(
        item_id=segmentation.item_id,
        video_file=segmentation.video_file,
        method=method,
        segments=labeled_segments,
    )
