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
├── silence.py           `references/silence.wav` (silêncio digital) por item e, opcionalmente, GT preenchido com silêncio; hoje o GT só tem música (`python -m mirbench.silence --dataset D [--remove]`)
├── segmentation/        um arquivo por método + registro SEGMENTERS (_common.py: utilitários compartilhados)
├── identification/      um arquivo por método + registro IDENTIFIERS
├── preprocessing/       source_separation.py (BandIt Plus via MSST subprocess)
├── benchmark/           segmentation.py (boundary F1), identification.py (segment accuracy), pipeline.py (frame_accuracy), rescore.py (repontuação sem reclassificar), report.py (tabelas de docs/results.md)
└── cli/main.py          argparse: segment, identify, bench-segmentation, bench-identification, bench-pipeline, bench-all, update-readme, rescore
experiments/             pesquisa fora do pacote (não registra métodos); hoje só segmentation_ablation/ (ver `experiments/segmentation_ablation/README.md`); `paper_tables.py` gera as tabelas LaTeX do paper, os blocos `mirbench:paper:*` de `docs/results.md` (`--readme`) e o bloco `mirbench:paper:summary` do `README.md` (`--summary`) a partir de `results/`
docs/gt_revision/        lista do que mudou no ground truth na revisão de 15/11/2026 (o dataset em si não é versionado)
```

## Cache incremental e tabelas de resultados

- Os benchmarks são **incrementais**: cada `results/bench_*.json` é também o cache.
  `run_*_benchmark(cache_path=...)` reaproveita itens já presentes no arquivo apontado
  e só recalcula os que faltam. `benchmark.load_cached_items` lê o dict `items` de um
  JSON anterior; um cache ilegível é tratado como ausente, nunca como erro. `force=True`
  ignora o cache inteiro; `force_items` recalcula só os `item_ids` listados. Isso é o
  que torna barato acrescentar itens novos ao dataset (só o custo dos itens novos).
- `bench-all` roda todos os métodos registrados dos dois lados com cache, **segue em
  frente se um método falhar** (reporta as falhas no fim, não aborta), e no fim chama
  `update_readme_tables`. **`bench-pipeline` não é incluído no `bench-all`** — requer
  escolha explícita de par (segmentador, identificador).
- As três tabelas de resultados ficam em `docs/results.md`, entre marcadores HTML
  (`<!-- mirbench:results:segmentation -->`, `:identification`, `:pipeline`).
  `report.py` regrava só o conteúdo entre os marcadores a partir de `results/*.json`
  — **não editar os números à mão**; rodar `mirbench update-readme` (ou `bench-all`).
  Remover os dois primeiros marcadores quebra o update (`ValueError`); o marcador de
  pipeline é opcional — se não estiver no documento, `update_readme_tables` pula essa
  tabela silenciosamente. O `README.md` só tem o bloco `<!-- mirbench:paper:summary -->`, regravado por
  `paper_tables --summary README.md`; a documentação extensa mora em `docs/` (instalação, uso, métodos, resultados, reprodução).
  Resultados com `source_separation != none` não entram nas tabelas.

## O silêncio no GT (tentado em 17/11/2026, desfeito em 18/11/2026)

Em 17/11/2026 cada item ganhou `references/silence.wav` (60 s de silêncio digital) e o GT passou a ter um segmento `silence.wav` em cada
lacuna de ao menos 1 s, para que os identificadores pudessem responder "silêncio". Em 18/11/2026 os segmentos de silêncio saíram do GT
(`python -m mirbench.silence --dataset D --remove`): **o GT só tem música e o tempo não anotado fica sem classe**, como antes. O motivo
é que a lacuna não é silêncio de verdade (é música não anotada, efeito, diálogo), e perguntar "silêncio" para ela só mede o que o
anotador não escreveu.

- A pontuação por tempo não depende disso: `pipeline.frame_labels` já dá o rótulo `NO_MUSIC` (`== SILENCE_FILE`) ao tempo que o GT
  não cobre e ao que nenhum trecho previsto cobre, então o e2e continua igual. A identificação sobre o GT (`bench-identification`) só
  consulta os trechos de música.
- `references/silence.wav` também saiu do catálogo de todos os itens (`--remove --drop-reference`, que apaga junto o embedding em
  cache `.nmfp_cache/silence.npy`): nenhum identificador responde "silêncio", e `NO_MUSIC` só aparece como rótulo do tempo que o GT
  ou os trechos previstos não cobrem.
- Se o silêncio voltar ao catálogo: o chroma apara o silêncio das referências (`librosa.effects.trim`) e descarta a faixa, e o
  Dejavu não gera impressões de um sinal vazio; nenhum dos dois responde silêncio.
- `python -m mirbench.silence --dataset D` (sem `--remove`) refaz o GT com silêncio, idempotente. Os resultados de antes de 17/11/2026
  (GT sem silêncio) estão em `results/stale_no_silence/` e `runs/stale_no_silence/`; a identificação do Dejavu e do Dejavu tuned que
  ficou em `results/` e `runs/` foi rodada com o GT preenchido e está obsoleta. Todos precisam ser refeitos de qualquer modo, porque
  as fronteiras e rótulos do GT mudaram em 11 jogos (ver `docs/gt_revision/`).
- `scripts/apply_gt_additions.py` aplica revisões do GT listadas em `docs/gt_revision/*.json` e só refaz o silêncio se o GT do item
  ainda tiver segmentos de silêncio.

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
- Abstenção por confiança **não é** pós-processamento de segmentos: `--min-confidence` (com `--metric majority`
  ou `selective`) só **descarta** trechos inteiros na hora de medir; fronteiras, rótulos e ordem dos demais não
  mudam e nada é fundido. `identify` continua devolvendo todos os trechos.
- `bench-identification` roda sobre as fronteiras do **ground truth**, não sobre a saída
  de um segmentador — é isso que isola a métrica de classificação da de segmentação.

## Adicionando um método novo

Um arquivo novo em `segmentation/` ou `identification/` + uma linha no registro
(`SEGMENTERS` / `IDENTIFIERS`). Um commit por método.

## Dependências

`pydantic`, `librosa`, `scipy`, `numpy`, `mir_eval`, `tqdm` (core). `mysql-connector-python`,
`pydub`, `matplotlib` + `dejavu` (git com `--no-deps`, não PyPI) no extra `dejavu`.
`torch`, `transformers` no extra `encodec`. `imagebind` (git, CC-BY-NC 4.0) +
`setuptools<81` no extra `imagebind`. `ml-collections`, `omegaconf`, `pytorch-lightning`,
`asteroid-filterbanks`, `pb-bss-eval`, `spafe==0.3.2`, `pedalboard`, `torch-audiomentations`,
`audiomentations==0.24.0`, `pyAudioAnalysis>=0.3.14`, `panns-inference>=0.1.1` no extra
`ossl` (requer clone de ZFTurbo/MSST em `MIRBENCH_MSS_DIR`; `asteroid` instalar com
`--no-deps` — `pesq` não compila em Python 3.11/Windows). `pytest`, `soundfile` no extra `dev`.

## Métodos registrados

| Registro | Chave | Módulo |
|---|---|---|
| `SEGMENTERS` | `self_similarity`, `energy`, `music_events`, `fixed_grid`, `gated_grid` | `segmentation/self_similarity.py`, `segmentation/energy.py`, `segmentation/music_events.py`, `segmentation/fixed_grid.py`, `segmentation/gated_grid.py` |
| `IDENTIFIERS` | `dejavu`, `dejavu_tuned`, `chroma`, `encodec`, `imagebind`, `nmfp` | `identification/dejavu.py`, `identification/dejavu_tuned.py`, `identification/chroma.py`, `identification/encodec.py`, `identification/imagebind.py`, `identification/nmfp.py` |

## Notas de implementação por método

- `nmfp.py`: ponte para um ambiente separado (`afp`, TensorFlow; no Windows, dentro do WSL2 via `scripts/nmfp/`). Os caminhos vêm de `MIRBENCH_NMFP_PYTHON`, `MIRBENCH_NMFP_CONFIG` e `MIRBENCH_NMFP_EXTRACTION` (`load_settings`); não reintroduzir caminhos de máquina no código. O modelo é o `nmfp-triplet` público dos autores (Zenodo 10.5281/zenodo.15719945). Embeddings das referências são cacheados em `<references>/.nmfp_cache/`; o cache só vale se estiver **completo** (`_missing_embeddings`) e a ponte exige todos os `.npy` esperados (`_require_embeddings`) — o `extraction.py` termina com SIGTERM mesmo em sucesso, então não se valida pelo código de saída. Armadilhas já vistas: (1) oneDNN em CPU quebra o LayerNorm em float16 (use `TF_ENABLE_ONEDNN_OPTS=0`) e só o 1º arquivo de cada chamada era gravado; (2) com UM único arquivo o script grava `<saída>.npy` ao lado da pasta (`_collect_single_file_output`).
- `runs/`: detalhe por segmento gerado por `bench-identification --runs-dir` (`bench_identification_<método>.json`) e por trecho previsto gerado por `bench-pipeline --runs-dir` (`<seg>_<id>[_majority].json`, ver `segment_detail`); `results/` é o resumo que alimenta `docs/results.md` (não misturar os dois formatos — `bench-pipeline --runs-dir` não altera o `-o`). Com `--runs-dir` o cache de `results/` só vale para itens que já têm detalhe gravado.
- `rescore` (`benchmark/rescore.py`): o ground truth só entra na hora de pontuar, então depois de revisar o GT as predições gravadas em `runs/` continuam valendo e `mirbench rescore --dataset D` refaz as notas sem reclassificar: `runs/bench_identification_*.json` (rótulo de GT, `correct`, `segment_accuracy`) e, de cada detalhe de pipeline `runs/<seg>_<id>.json`, todos os `results/bench_pipeline_<seg>_<id>*.json` do par (frame, majority e selective, mantendo a métrica e o `--min-confidence` de cada um). O detalhe de pipeline serve a todas as métricas, então basta rodar `bench-pipeline --runs-dir` uma vez por par. Itens que saíram do dataset são descartados. Se as fronteiras do GT mudaram (identificação) ou o limite de áudio do item mudou (pipeline), o detalhe é **obsoleto** e `rescore` aborta sem gravar nada: reclassifique/rode aquele item de novo. Por padrão só mexe nos detalhes sem separação de fontes (`--source-separation`). `results/stale_old_gt/` e `runs/stale_old_gt/` guardam as rodadas `cinematic` feitas com o GT anterior; não entram nas tabelas.
- A segmentação (F1 de fronteiras) não guarda os trechos previstos: se as **fronteiras** do GT mudarem, rode `bench-segmentation --force-items <itens>` (mudança só de rótulo não afeta a segmentação).
- `encodec.py`: trunca trecho de consulta e referência a `SNIPPET_SEC` (60 s; era 15 s até 09/2026) antes da
  média temporal dos vetores contínuos do encoder — sem isso, trechos de consulta
  longos (dataset tem até ~370s) colapsam para um vetor quase constante e perdem todo
  sinal discriminativo (verificado empiricamente, não é só teoria). Mesmo com a
  correção, o desempenho varia muito por item — ver `docs/results.md`.
- `imagebind.py`: monkeypatcha `torchaudio.load` pra ler via `soundfile` antes de
  chamar `imagebind.data.load_and_transform_audio_data` — o `torchaudio.load` das
  versões atuais delega pro backend `torchcodec`, que exige bibliotecas nativas do
  FFmpeg numa versão específica (só reconhece até a 6; o FFmpeg 8 já usado no projeto
  não é aceito). Como os arquivos passados são sempre WAVs simples gravados por nós
  (`write_wav`), ler via `soundfile` direto é mais simples e mais robusto do que tentar
  alinhar as bibliotecas nativas do FFmpeg. Ver `_patch_torchaudio_load` pro raciocínio
  completo. `_load_model` constrói o modelo direto no dispositivo e lê o checkpoint com `mmap` (evita ~9 GB de cópias na RAM; o pico do processo cai de >20 GB para ~16 GB comprometidos). **Cuidado**: não tente "consertar" isso trocando a versão do `torchaudio`
  — já foi tentado (downgrade pra 2.4.0) e isso puxa uma versão de `torch` incompatível
  com o `numpy` já instalado, quebrando os outros métodos (`encodec` inclusive).
- `music_events.py`: não usa `pyAudioAnalysis.audioSegmentation.silence_removal`
  diretamente — o dep chain desse pacote (`hmmlearn`, `eyed3`, `imbalanced-learn`,
  `plotly`, ...) é muito pesado para Windows; o algoritmo de silêncio (energia por
  frame, threshold = 0.2*Ehigh + 0.8*Elow, Elow/Ehigh = decil inf/sup) foi replicado
  diretamente em `_silence_removal`. PANNs Cnn14 (`panns-inference`) usa `wget` para
  baixar checkpoints, que não existe no Windows — o `music_events.py` baixa o checkpoint
  via `urllib.request.urlretrieve` antes de instanciar `AudioTagging`, e o CSV de labels
  do AudioSet (`panns_data/class_labels_indices.csv`) precisa existir em `~/panns_data/`
  (também baixável via urllib; `panns_inference.config` baixa com `wget` no import, então
  deve ser pré-baixado antes do primeiro import em Windows).
- `bench-pipeline` (`benchmark/pipeline.py`): roda o segmentador `seg_method` e
  passa **as fronteiras dele** para `identify_item(..., segmentation=seg_result)` —
  as duas etapas contribuem para o erro. `--metric frame` (default): `frame_accuracy`,
  grade de 1s, ponto central de cada frame. `--metric majority`: `majority_vote_accuracy`
  — por trecho *previsto*, acerta se o rótulo bate com o do ground truth que **mais
  tempo** ocupa dentro daquele trecho (soma de sobreposição via `majority_gt_label`,
  não ponto central — divergem quando há 2+ fronteiras de GT dentro de um mesmo
  trecho previsto). `--metric selective --min-confidence X`: mesma grade de 1 s, mas o
  espaço amostral são só os frames cobertos por trechos com `confidence >= X` (`unknown`
  também sai); reporta `selective_accuracy` (acerto do que ficou), `loss_rate` (fração do
  tempo sem resposta, **inclui** o que o segmentador já deixava descoberto) e
  `mean_confidence` (do que ficou), mais `frame_accuracy` com o descarte e
  `music_coverage`; os `mean_*` pesam itens igual e os `pooled_*` somam frames. Detalhe por
  trecho vai para `<seg>_<id>_selective.json`. A escala da confidence varia por método. Por padrão todo trecho previsto conta (`unknown` = erro); `--min-confidence X` (só com `majority`) transforma `unknown` e `confidence < X` em abstenções e o JSON registra `coverage`, `min_confidence` e `mean_coverage` — sempre reportar a cobertura junto da acurácia. `majority` e `frame` vão para tabelas separadas no README (`build_pipeline_table`). `--seg-method ground_truth` é um pseudo-segmentador: usa as
  fronteiras do GT como entrada da identificação (nenhum segmentador roda) — dá o
  teto do pipeline para um `id_method` na mesma métrica. **Não** faz parte do
  `bench-all` — requer escolha explícita de par. O cache usa o mesmo mecanismo de
  `load_cached_items` dos outros benchmarks e é ciente da métrica (um item cujo
  registro não tem a chave da métrica pedida é recalculado, não reaproveitado errado).
  O marcador de pipeline em `docs/results.md` é opcional; se ausente, `update_readme_tables`
  ignora silenciosamente (não levanta `ValueError`).
- `source_separation.py` (`preprocessing/`): invoca `inference.py` do MSST via
  subprocess (não importa o código de treino). Config BandIt Plus e checkpoint (~142MB)
  são baixados para `~/.cache/mirbench/` no primeiro uso. O stem de saída está em
  `out/input/music.wav`. Requer `MIRBENCH_MSS_DIR` apontando para clone local do MSST.
