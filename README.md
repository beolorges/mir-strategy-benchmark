# mirbench

**Musical Retrieval Identification Benchmarking** — CLI para avaliação desacoplada de segmentação e identificação musical em vídeos de gameplay.

O projeto avalia duas etapas de forma independente, sem qualquer pós-processamento (sem merge de trechos):

1. **Segmentação** — recebe o vídeo e devolve os intervalos de troca de música (tempos, sem rótulo).
2. **Identificação** — recebe o vídeo e os tempos, e devolve os mesmos intervalos com um rótulo (`file`) e uma confiança (`confidence`) anexados.

A identificação é avaliada sobre as fronteiras do *ground truth* (segmentação perfeita), o que isola o erro de classificação do erro de fronteira. O **pipeline** junta as duas etapas: o identificador roda sobre as fronteiras que o segmentador produziu, e `frame_accuracy` mede, em frames de 1 s, quanto do vídeo recebe a faixa certa.

## Resultados em resumo

Nos 19 itens validados do dataset (detalhes, comparações pareadas e descarte por confiança em [docs/results.md](docs/results.md)):

<!-- mirbench:paper:summary -->
**Identificação sobre as fronteiras do ground truth** (`segment_accuracy`)

| Identificador | segment_accuracy |
|---|---|
| `nmfp` | 0.918 |
| `dejavu_tuned` | 0.809 |
| `dejavu` | 0.787 |
| `chroma` | 0.698 |
| `encodec` | 0.490 |
| `imagebind` | 0.371 |

**Pipeline completo por segmentador** (`frame_accuracy`; `teto` = `A*_C`, o máximo que o segmentador permite com classificador perfeito)

| Segmentador | F1@3s | teto | `nmfp` | `dejavu_tuned` | `chroma` |
|---|---|---|---|---|---|
| `gated_grid` | 0.306 | 0.890 | 0.799 | 0.694 | 0.272 |
| `fixed_grid` | 0.239 | 0.839 | 0.743 | 0.648 | 0.201 |
| `self_similarity` | 0.397 | 0.829 | 0.721 | 0.646 | 0.432 |
| `energy` | 0.483 | 0.693 | 0.515 | 0.519 | 0.419 |
<!-- /mirbench:paper:summary -->

- **A segmentação limita o resultado.** O teto é o `frame_accuracy` de um classificador perfeito sobre as fronteiras daquele segmentador; o pipeline com o `nmfp` fica perto dele nos três melhores segmentadores.
- **O F1 de fronteiras não prediz o pipeline.** A grade cega (`fixed_grid`) tem o pior F1 e um teto acima do `self_similarity`; o `energy` tem o melhor F1 e o pior teto.
- **O melhor classificador é o `nmfp`** (fingerprint neural), com folga sobre o fingerprinting exato (Dejavu) e o croma; `encodec` e `imagebind` ficam bem atrás.
- **Descartar trechos de baixa confiança** eleva o acerto do que sobra (com `gated_grid` × `nmfp`, 0,90 de acerto custa cerca de 31% do tempo), mas só vale com `nmfp` e boa segmentação, e não melhora a `frame_accuracy`.

## Início rápido

```bash
pip install -e ".[dev]"                 # pacote base; os métodos opcionais têm extras (ver docs/installation.md)
```

Um item, nas duas etapas:

```bash
mirbench segment --video dataset/items/<item_id>/video.mp4 --method self_similarity -o segments.json
mirbench identify --video dataset/items/<item_id>/video.mp4 --segments segments.json \
                  --references dataset/items/<item_id>/references --method chroma -o labels.json
```

O dataset é uma pasta `items/<item_id>/` com `video.mp4`, `references/` (o catálogo de faixas) e `ground_truth.json` (ver [layout do dataset](docs/installation.md#layout-do-dataset)). Com ele, o benchmark completo e o pipeline são:

```bash
mirbench bench-all --dataset ./dataset                                   # segmentação e identificação de todos os métodos
mirbench bench-pipeline --dataset ./dataset --seg-method gated_grid --id-method nmfp -o results/bench_pipeline_gated_grid_nmfp.json
```

Requer Python 3.11 e `ffmpeg` no PATH.

## Métodos

| Etapa | Métodos |
|---|---|
| Segmentação | `fixed_grid`, `gated_grid`, `energy`, `self_similarity`, `music_events` |
| Identificação | `nmfp`, `dejavu`, `dejavu_tuned`, `chroma`, `encodec`, `imagebind` |

Descrição de cada um e das métricas em [docs/methods-and-metrics.md](docs/methods-and-metrics.md).

## Documentação

| Documento | Conteúdo |
|---|---|
| [docs/results.md](docs/results.md) | Resultados completos: segmentação e teto, identificação, pipelines, abstenção por confiança, comparações pareadas |
| [docs/installation.md](docs/installation.md) | Requisitos, extras (`dejavu`, `encodec`, `imagebind`, `ossl`, `nmfp`), layout do dataset, banco do Dejavu |
| [docs/usage.md](docs/usage.md) | Comandos, flags, pipeline e `--runs-dir` |
| [docs/methods-and-metrics.md](docs/methods-and-metrics.md) | Métodos de segmentação e identificação, métricas |
| [docs/reproduce.md](docs/reproduce.md) | Reproduzir os resultados, `rescore`, custo computacional, testes |
| [docs/gt_revision/](docs/gt_revision/) | Revisão do ground truth |
| [experiments/segmentation_ablation/](experiments/segmentation_ablation/README.md) | Harness de pesquisa (ablação do `self_similarity`, tetos, descarte por confiança) |
