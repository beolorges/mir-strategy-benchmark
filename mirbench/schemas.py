"""Contratos de I/O das duas entradas do CLI.

O ponto central deste módulo é `label_segments`: a identificação **acrescenta o campo
`file` e nada mais**. Os tempos que entram são exatamente os que saem — o rótulo é
casado por índice com o segmento, e não há caminho de código capaz de mexer numa
fronteira.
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
    """Um trecho de música com a faixa de referência atribuída."""

    file: str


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


def label_segments(
    segmentation: SegmentationResult,
    labels: list[str],
    method: str,
) -> IdentificationResult:
    """
    Casa `labels[i]` com `segmentation.segments[i]` e devolve o resultado rotulado.

    Os campos de tempo são copiados verbatim do segmento original: nenhum
    arredondamento, reordenação, mesclagem ou descarte acontece aqui.
    """
    if len(labels) != len(segmentation.segments):
        raise ValueError(
            f"esperado um rótulo por segmento: {len(segmentation.segments)} "
            f"segmento(s), {len(labels)} rótulo(s)"
        )
    return IdentificationResult(
        item_id=segmentation.item_id,
        video_file=segmentation.video_file,
        method=method,
        segments=[
            LabeledSegment(**segment.model_dump(), file=label)
            for segment, label in zip(segmentation.segments, labels)
        ],
    )
