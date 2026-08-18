# mirbench

Musical Retrieval Identification Benchmarking CLI — segmentação e identificação
musical **desacopladas**, sem nenhuma etapa de pós-processamento (sem merges de
trechos).

## Package layout

```
mirbench/
├── schemas.py           pydantic: Segment, LabeledSegment, SegmentationResult, IdentificationResult
├── audio.py             extração de áudio (ffmpeg), load/slice/write de waveform
├── dataset.py           descoberta de items/ no dataset
├── segmentation/        um arquivo por método + registro SEGMENTERS (_common.py: utilitários compartilhados)
├── identification/      um arquivo por método + registro IDENTIFIERS
├── benchmark/           segmentation.py (boundary F1), identification.py (segment accuracy), report.py (tabelas do README)
└── cli/main.py          argparse: segment, identify, bench-segmentation, bench-identification, bench-all, update-readme
```

## Cache incremental e tabelas do README

- Os benchmarks são **incrementais**: cada `results/bench_*.json` é também o cache.
  `run_*_benchmark(cache_path=...)` reaproveita itens já presentes no arquivo apontado
  e só recalcula os que faltam. `benchmark.load_cached_items` lê o dict `items` de um
  JSON anterior; um cache ilegível é tratado como ausente, nunca como erro. `force=True`
  ignora o cache inteiro; `force_items` recalcula só os `item_ids` listados. Isso é o
  que torna barato acrescentar itens novos ao dataset (só o custo dos itens novos).
- `bench-all` roda todos os métodos registrados dos dois lados com cache, **segue em
  frente se um método falhar** (reporta as falhas no fim, não aborta), e no fim chama
  `update_readme_tables`.
- As duas tabelas de resultados do README ficam entre marcadores HTML
  (`<!-- mirbench:results:segmentation -->` / `:identification`). `report.py` regrava só
  o conteúdo entre os marcadores a partir de `results/*.json` — **não editar os números
  à mão**; rodar `mirbench update-readme` (ou `bench-all`). Remover os marcadores quebra
  o update (`ValueError`).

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
  deste projeto.
- `bench-identification` roda sobre as fronteiras do **ground truth**, não sobre a saída
  de um segmentador — é isso que isola a métrica de classificação da de segmentação.

## Adicionando um método novo

Um arquivo novo em `segmentation/` ou `identification/` + uma linha no registro
(`SEGMENTERS` / `IDENTIFIERS`). Um commit por método.

## Dependências

`pydantic`, `librosa`, `scipy`, `numpy`, `mir_eval` (core). `mysql-connector-python`,
`pydub`, `matplotlib` + `dejavu` (git com `--no-deps`, não PyPI) no extra `dejavu`.
`torch`, `transformers` no extra `encodec`. `imagebind` (git, CC-BY-NC 4.0) +
`setuptools<81` no extra `imagebind`. `pytest`, `soundfile` no extra `dev`.

## Métodos registrados

| Registro | Chave | Módulo |
|---|---|---|
| `SEGMENTERS` | `self_similarity`, `energy` | `segmentation/self_similarity.py`, `segmentation/energy.py` |
| `IDENTIFIERS` | `dejavu`, `chroma`, `encodec`, `imagebind` | `identification/dejavu.py`, `identification/chroma.py`, `identification/encodec.py`, `identification/imagebind.py` |

## Notas de implementação por método

- `encodec.py`: trunca trecho de consulta e referência a `SNIPPET_SEC` (15s) antes da
  média temporal dos vetores contínuos do encoder — sem isso, trechos de consulta
  longos (dataset tem até ~370s) colapsam para um vetor quase constante e perdem todo
  sinal discriminativo (verificado empiricamente, não é só teoria). Mesmo com a
  correção, o desempenho varia muito por item — ver README.md.
- `imagebind.py`: monkeypatcha `torchaudio.load` pra ler via `soundfile` antes de
  chamar `imagebind.data.load_and_transform_audio_data` — o `torchaudio.load` das
  versões atuais delega pro backend `torchcodec`, que exige bibliotecas nativas do
  FFmpeg numa versão específica (só reconhece até a 6; o FFmpeg 8 já usado no projeto
  não é aceito). Como os arquivos passados são sempre WAVs simples gravados por nós
  (`write_wav`), ler via `soundfile` direto é mais simples e mais robusto do que tentar
  alinhar as bibliotecas nativas do FFmpeg. Ver `_patch_torchaudio_load` pro raciocínio
  completo. **Cuidado**: não tente "consertar" isso trocando a versão do `torchaudio`
  — já foi tentado (downgrade pra 2.4.0) e isso puxa uma versão de `torch` incompatível
  com o `numpy` já instalado, quebrando os outros métodos (`encodec` inclusive).
