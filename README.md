# mirbench

Musical Retrieval Identification Benchmarking CLI.

Duas etapas **desacopladas**, sem nenhum pós-processamento (sem merges de trechos):

1. **Segmentação** — recebe só o vídeo, devolve as trocas de música (tempos, sem rótulo).
2. **Identificação** — recebe o vídeo + os tempos, devolve os mesmos tempos com um rótulo (`file`) e uma confiança (`confidence`, opcional e específica de cada método) anexados.

Dois benchmarks separados avaliam cada etapa isoladamente. A identificação é sempre
medida sobre as fronteiras do *ground truth* (segmentação oráculo), para não misturar
erro de fronteira com erro de classificação.

## Instalação

```bash
pip install -e ".[dev]"
```

Para o método `dejavu` (identificação), veja `docker-compose.yml` e instale o extra
`dejavu` (ver seção abaixo).

## Layout do dataset

```
dataset/
└── items/
    └── <item_id>/
        ├── video.mp4
        ├── references/*.mp3      ← catálogo de referência daquele item
        └── ground_truth.json     ← schema de IdentificationResult
```

Importe a partir do dataset do TCC (`tcc/vmdb/dataset`):

```bash
mirbench import-vmdb --source ../tcc/vmdb/dataset --dest ./dataset
```

## Uso

```bash
# entrada 1 — segmentação (só vídeo)
mirbench segment --video dataset/items/<item_id>/video.mp4 \
                  --method self_similarity -o segments.json

# entrada 2 — identificação (vídeo + tempos)
mirbench identify --video dataset/items/<item_id>/video.mp4 \
                  --segments segments.json \
                  --references dataset/items/<item_id>/references \
                  --method dejavu -o labels.json

# benchmarks
mirbench bench-segmentation   --dataset ./dataset --method self_similarity
mirbench bench-identification --dataset ./dataset --method dejavu
```

## Métodos

### Segmentação (recebe só o vídeo)

| Método | Descrição |
|---|---|
| `self_similarity` | Gate de energia/planaridade para achar regiões musicais + picos de novidade de Foote sobre a auto-similaridade de croma para cortar trocas de música. |

### Identificação (recebe vídeo + tempos)

| Método | Descrição |
|---|---|
| `dejavu` | Fingerprinting acústico via [Dejavu](https://github.com/worldveil/dejavu) (constellation map + hashing). Requer MySQL — veja `docker-compose.yml`. |

## Métricas

- **Segmentação**: boundary F-measure (`mir_eval.segment.detection`) com tolerância de
  0.5s e 3s.
- **Identificação**: `music_accuracy` (tempo correto / tempo total de música no GT) e
  `full_accuracy` (tempo correto de música + silêncio corretamente identificado / tempo
  total).

## Testes

```bash
pytest                 # suíte completa, sem Docker
pytest -m docker        # inclui os testes de integração do Dejavu (requer MySQL rodando)
```
