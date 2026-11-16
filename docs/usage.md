# Uso

## Rodada única (um item)

```bash
# Etapa 1 — segmentação
mirbench segment --video dataset/items/<item_id>/video.mp4 \
                 --method self_similarity \
                 -o segments.json

# Etapa 2 — identificação
mirbench identify --video dataset/items/<item_id>/video.mp4 \
                  --segments segments.json \
                  --references dataset/items/<item_id>/references \
                  --method chroma \
                  -o labels.json
```

## Benchmarks isolados

```bash
# Segmentação — boundary F-measure vs. ground truth
mirbench bench-segmentation --dataset ./dataset --method self_similarity
mirbench bench-segmentation --dataset ./dataset --method energy
mirbench bench-segmentation --dataset ./dataset --method music_events   # requer extra ossl

# Identificação — segment_accuracy vs. ground truth (sobre fronteiras oráculo)
mirbench bench-identification --dataset ./dataset --method chroma
mirbench bench-identification --dataset ./dataset --method encodec
mirbench bench-identification --dataset ./dataset --method imagebind
mirbench bench-identification --dataset ./dataset --method dejavu       # requer MySQL
mirbench bench-identification --dataset ./dataset --method nmfp         # requer o extra nmfp (variáveis MIRBENCH_NMFP_*)

# Com separação de fontes (requer extra ossl + stems pré-computados)
mirbench precompute-separation --dataset ./dataset
mirbench bench-identification --dataset ./dataset --method chroma --source-separation cinematic
```

## Pipeline end-to-end

```bash
mirbench bench-pipeline --dataset ./dataset \
                        --seg-method self_similarity \
                        --id-method chroma \
                        -o results/bench_pipeline_self_similarity_chroma.json
```

`bench-pipeline` mede `frame_accuracy` — o único número que avalia segmentação e identificação em conjunto. O identificador roda sobre as fronteiras produzidas pelo segmentador, então as duas etapas contribuem para o erro. Não é executado pelo `bench-all`; requer escolha explícita do par segmentador/identificador.

Para a métrica por trecho, use `--metric majority` (opcionalmente com `--min-confidence`, que habilita a abstenção e é registrado no JSON junto com a cobertura):

```bash
mirbench bench-pipeline --dataset ./dataset --seg-method fixed_grid --id-method dejavu_tuned \
                        --metric majority -o results/bench_pipeline_fixed_grid_dejavu_tuned_majority.json
mirbench bench-pipeline --dataset ./dataset --seg-method fixed_grid --id-method dejavu_tuned \
                        --metric majority --min-confidence 0.01 \
                        -o results/bench_pipeline_fixed_grid_dejavu_tuned_majority_conf001.json
```

O cache é ciente da métrica e do limiar: um item medido com outro `--min-confidence` é recalculado.

Para analisar os erros do pipeline (hubs, janelas mistas, sobre-segmentação, voto entre janelas vizinhas), use `--runs-dir`, que grava a predição de **cada trecho previsto** além do resumo:

```bash
mirbench bench-pipeline --dataset ./dataset --seg-method fixed_grid --id-method nmfp \
                        -o results/bench_pipeline_fixed_grid_nmfp.json --runs-dir runs
# → runs/fixed_grid_nmfp.json  (com --metric majority: runs/fixed_grid_nmfp_majority.json)
```

O arquivo de detalhe traz, por item, `effective_limit_sec` e a lista `segments` com todos os trechos, inclusive `unknown`: `start_time`, `end_time`, `pred`, `confidence` (exatamente como saíram do segmentador e do identificador, sem arredondar nem mesclar), `gt` (rótulo de GT majoritário no intervalo, o mesmo de `--metric majority`), `correct` (`pred == gt`), `gt_purity` (fração da duração do trecho ocupada pelo `gt`; 0 se não há GT) e `gt_labels` (nº de rótulos de GT distintos que se sobrepõem ao trecho). O `-o` (resumo em `results/`, fonte das tabelas) não muda de formato nem de números. Como o cache de `-o` não guarda detalhe por trecho, com `--runs-dir` um item só é reaproveitado se já tiver detalhe gravado; os demais são recalculados. Detalhes de itens fora da rodada (`--items`) são preservados, e um detalhe gravado com outra `--source-separation` é descartado.

## Todos os métodos de uma vez

```bash
mirbench bench-all --dataset ./dataset
mirbench update-readme   # só regrava as tabelas a partir de results/*.json, sem rodar nada
```

### Flags comuns

| Flag | Descrição |
|---|---|
| `-o <arquivo.json>` | Salva o resultado e serve de cache incremental em rodadas futuras |
| `--items <id> [<id>...]` | Processa apenas os itens especificados |
| `--force` | Ignora o cache e recalcula todos os itens |
| `--force-items <id> [<id>...]` | Recalcula apenas os itens especificados, mantendo o restante do cache |
| `--limit <segundos>` | Limita o áudio processado por item (padrão: 1800 s) |
| `--runs-dir <dir>` | (`bench-identification`) Grava também o detalhe por segmento (`gt`, `pred`, `correct`, `confidence`) em `<dir>/bench_identification_<método>.json`; recalcula todos os itens. (`bench-pipeline`) Grava o detalhe de cada trecho previsto em `<dir>/<seg>_<id>[_majority].json`; recalcula só os itens sem detalhe (ver "Pipeline end-to-end") |
| `--source-separation cinematic` | Aplica separação de fontes BandIt Plus ao áudio de consulta antes da identificação |
