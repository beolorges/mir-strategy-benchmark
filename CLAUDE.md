# mirbench

Musical Retrieval Identification Benchmarking CLI — espelha `tcc/chords`, mas com
segmentação e identificação **desacopladas** e **sem pós-processamento** (sem merges).

## Package layout

```
mirbench/
├── schemas.py           pydantic: Segment, LabeledSegment, SegmentationResult, IdentificationResult
├── audio.py             extração de áudio (ffmpeg), load/slice/write de waveform
├── dataset.py           descoberta de items/ no dataset
├── segmentation/        um arquivo por método + registro SEGMENTERS (_common.py: utilitários compartilhados)
├── identification/      um arquivo por método + registro IDENTIFIERS
├── benchmark/           segmentation.py (boundary F1), identification.py (music/segment accuracy)
├── importers/vmdb.py    mapeia tcc/vmdb/dataset para o layout novo
└── cli/main.py          argparse: segment, identify, bench-segmentation, bench-identification, import-vmdb
```

## Contratos que não podem quebrar

- `mirbench segment` devolve tempos **sem** campo `file`.
- `mirbench identify` recebe um `SegmentationResult` e devolve um `IdentificationResult`
  com **os mesmos tempos, byte a byte** — só acrescenta `file` e `confidence`. Ver
  `mirbench.schemas.label_segments`, coberto por
  `tests/test_schemas.py::test_label_segments_only_adds_file_and_confidence`. Não
  introduzir merges, reordenação ou arredondamento nesse caminho.
- Métodos de identificação devolvem `list[tuple[str, float | None]]` (rótulo,
  confidence) — `confidence` é `None` quando o método não produz uma medida
  (escala e definição variam por método; ver `identification/__init__.py`).
- Nenhuma estratégia de pós-processamento (merge de trechos, confidence-guided merge,
  same-label merge, sandwich merge) deve ser adicionada — decisão explícita do escopo
  deste projeto, ao contrário de `tcc/chords`.
- `bench-identification` roda sobre as fronteiras do **ground truth**, não sobre a saída
  de um segmentador — é isso que isola a métrica de classificação da de segmentação.

## Adicionando um método novo

Um arquivo novo em `segmentation/` ou `identification/` + uma linha no registro
(`SEGMENTERS` / `IDENTIFIERS`). Um commit por método.

## Dependências

`pydantic`, `librosa`, `scipy`, `numpy`, `mir_eval` (core). `mysql-connector-python`,
`pydub`, `matplotlib` + `dejavu` (git com `--no-deps`, não PyPI) no extra `dejavu`.
`pytest`, `soundfile` no extra `dev`.

## Origem no TCC

- `self_similarity` ← `tcc/chords/chords/retrieval/models.py:196-233` (`_detect_music_segments`)
- `energy` ← mesmo arquivo, `_silence_boundaries` (linhas 170-193) sozinho — ablação de
  `self_similarity` sem a etapa de auto-similaridade
- `dejavu` ← Dejavu real (`worldveil/dejavu`), nunca avaliado de fato no TCC
  (`tcc/artigo_final.tex:641` usava o Modelo A como proxy)
- `chroma` ← `_chroma_pearson_loop` + pré-filtro de onset (linhas 90-153, 309-336,
  Fase 2 do Modelo C)
- `benchmark/identification.py` ← `music_accuracy` portado de
  `tcc/chords/chords/evaluate/benchmark.py:85-132`; `segment_accuracy` é próprio do
  mirbench (substitui o `full_accuracy` do TCC, que não faz sentido quando a
  segmentação usada é sempre a do ground truth — não há "silêncio" a acertar)

## Métodos registrados

| Registro | Chave | Módulo |
|---|---|---|
| `SEGMENTERS` | `self_similarity`, `energy` | `segmentation/self_similarity.py`, `segmentation/energy.py` |
| `IDENTIFIERS` | `dejavu`, `chroma` | `identification/dejavu.py`, `identification/chroma.py` |
