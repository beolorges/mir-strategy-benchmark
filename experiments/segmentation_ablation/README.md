# Harness de ablação (`segmentation_ablation`)

`experiments/segmentation_ablation/` é um harness de pesquisa, **fora do pacote `mirbench`**: não registra métodos novos nem alimenta as tabelas de `mirbench update-readme`. Ele ablaciona o gate de energia e a novidade de Foote do `self_similarity` (tamanho do kernel, features, janela, picos), com validação deixando um item de fora, e mede o teto do pipeline com rótulo oráculo.

```bash
# 1. Features por item (cache atômico em experiments/segmentation_ablation/.feature_cache/, ignorado pelo git)
python -m experiments.segmentation_ablation.run cache --dataset ./dataset --mem-cap-gb 12
# 2. Confere que o baseline do harness reproduz results/bench_segmentation_*.json
python -m experiments.segmentation_ablation.run check --dataset ./dataset
# 3. Grade pré-declarada (rodada 1: 1.200 configurações; --round 2: rodada exploratória de 216)
python -m experiments.segmentation_ablation.run grid --dataset ./dataset [--round 2]
# 4. Teto A* com classificador perfeito por segmentador, decomposição da perda (música não coberta, mistura silêncio-música, mistura de faixas) e razão pipeline/teto
python -m experiments.segmentation_ablation.ceiling_table --dataset ./dataset [--include-round2]
# 5. (fora do paper; resultados de 16-17/11 obsoletos, em results/stale_gt_revision/) Simula o descarte de janelas de baixa confiança sobre o detalhe por trecho de um pipeline (runs/<seg>_<id>.json)
python -m experiments.segmentation_ablation.confidence_discard --dataset ./dataset --detail runs/gated_grid_nmfp.json
# 5b. (idem) Ablation: normaliza a confiança por jogo (min-max, robusta, ranking) antes do corte e compara à mesma perda
python -m experiments.segmentation_ablation.confidence_normalization --dataset ./dataset --detail runs/gated_grid_nmfp.json
# 6. Pipeline ponta a ponta com a melhor configuração da rodada 2 (precisa das variáveis MIRBENCH_NMFP_*)
python -m experiments.segmentation_ablation.pipeline_check run --dataset ./dataset
python -m experiments.segmentation_ablation.pipeline_check report --dataset ./dataset
```

Os relatórios ficam em `experiments/segmentation_ablation/results/` (`report.md` da rodada 1, `round2/report.md` e `pipeline_selfsim_nmfp/`). A rodada 2 é **exploratória**: a grade e o critério foram escolhidos depois de ver a rodada 1, então serve para gerar hipóteses, não para confirmá-las. Medida de memória: a etapa `cache` do `foote` compromete ~10 GB (teto aplicado por Job Object do Windows; ver `memcap.py`).
