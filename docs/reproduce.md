# Reproduzir, custo e testes

As tabelas de [results.md](results.md) ficam entre marcadores HTML (`<!-- mirbench:results:* -->` e `<!-- mirbench:paper:* -->`) e são gerenciadas por código — **não edite os números manualmente**. Para reproduzir:

```bash
# Todos os benchmarks de segmentação e identificação (incremental — processa apenas itens ausentes do cache)
mirbench bench-all --dataset ./dataset

# Regravar as tabelas de docs/results.md a partir dos JSONs existentes (não roda nada)
mirbench update-readme

# Depois de revisar o ground truth: repontuar runs/ e results/ com as predições já gravadas, sem reclassificar
# (falha sem gravar nada se as fronteiras do GT ou o limite de áudio de algum item mudaram: aí é preciso rodar o item de novo)
mirbench rescore --dataset ./dataset

# Tabelas do paper (LaTeX), blocos de teto/descarte de docs/results.md e resumo do README
python -m experiments.segmentation_ablation.ceiling_table --dataset ./dataset --include-round2
python -m experiments.segmentation_ablation.confidence_normalization --dataset ./dataset --detail runs/gated_grid_nmfp.json
python -m experiments.segmentation_ablation.paper_tables --tex-dir <pasta do paper>/tables --readme docs/results.md --summary README.md
```

O mecanismo de cache é incremental: cada `results/bench_*.json` armazena os resultados por item. Ao rodar novamente, apenas os itens ausentes do arquivo são processados — adicionar um novo item ao dataset implica recalcular apenas esse item. Para forçar recálculo completo: `--force`. Para recalcular itens específicos: `--force-items <id>`.

`bench-all` continua em frente caso um método falhe (por exemplo, Dejavu sem MySQL disponível), reportando as falhas ao final.

## Custo computacional medido

Medido numa máquina com 20 threads de CPU, 15,7 GB de RAM e uma RTX 3060 de 6 GB, sobre os 20 itens da primeira rodada (30 min de áudio cada). Os valores são tempos de parede de uma rodada completa com `--force`.

| Etapa | Tempo | Pico de memória comprometida |
|---|---|---|
| Segmentação `fixed_grid` / `energy` | < 1 min | baixo |
| Segmentação `self_similarity` | ~70 min | ~10 GB |
| Identificação `dejavu` / `dejavu_tuned` (+ MySQL) | ~20 min cada | ~2 GB |
| Identificação `encodec` (GPU) | ~11 min | ~6 GB |
| Identificação `chroma` | ~108 min | ~5 GB |
| Identificação `imagebind` (GPU) | ~39 min | ~16 GB |
| Identificação `nmfp` (CPU, WSL2) | ~79 min | VM do WSL ≤ 7,6 GB |
| Separação de fontes BandIt Plus (GPU), 20 itens | ~194 min (~10 min/item) | ~15 GB |
| Pipeline `energy` × `dejavu_tuned` / × `chroma` | ~25 min / ~95 min | ~5 GB |
| Pipeline `self_similarity` × `dejavu_tuned` / × `chroma` | ~81 min / ~161 min | ~10 GB |
| Pipeline `fixed_grid` / `energy` × `nmfp` (duas métricas, uma identificação) | ~39 min / ~34 min | VM do WSL ≤ 7,6 GB |
| Pipeline `self_similarity` × `nmfp` (duas métricas, uma identificação) | ~94 min | ~11,5 GB (segmentação) |

Rodada de pipelines de 15–16/11/2026 (19 itens, uma por vez, mesma máquina; `fixed_grid` / `energy` / `self_similarity`): × `nmfp` 40 / 34 / 94 min, × `dejavu_tuned` 41 / 34 / 92 min, × `chroma` 88 / 94 / 142 min. A segmentação `self_similarity` falhou uma vez por `ArrayMemoryError` na separação harmônica (HPSS) do librosa (um pico de memória comprometida; sem outra etapa pesada conhecida em paralelo) e passou ao ser refeita sozinha.

Espaço em disco: o cache de áudio a 44,1 kHz (`<item>/.mirbench_cache/`) ocupa ~1,2 GB por item (~28 GB para os 20 itens), além dos stems (~150 MB por item). **Memória no Windows:** o limite real é a memória *comprometida* (RAM + arquivo de paginação), não a RAM física; um processo CUDA como o `imagebind` compromete ~16 GB sozinho. Rode **uma etapa pesada por vez** e feche navegadores antes das etapas de GPU.

## Testes

```bash
pytest                  # suíte completa, sem dependências externas
pytest -m docker        # inclui testes de integração do Dejavu (requer MySQL via docker compose up -d)
pytest -m torch         # inclui testes do Encodec (requer extra encodec)
pytest -m imagebind     # inclui testes do ImageBind (requer extra imagebind e checkpoint ~4,5 GB)
pytest -m ossl          # inclui testes de separação de fontes (requer extra ossl + MIRBENCH_MSS_DIR)
pytest experiments      # testes do harness de ablação (fora do `testpaths` padrão)
```
