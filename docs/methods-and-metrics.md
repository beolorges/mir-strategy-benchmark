# Métodos e métricas

Nenhum método aplica pós-processamento (merge de trechos, confidence-guided merge, same-label merge, sandwich merge) — decisão de escopo deliberada para isolar a contribuição de cada técnica.

## Segmentação

| Método | Descrição | Custo relativo |
|---|---|---|
| `self_similarity` | Novidade de Foote (2000): gate de energia/planaridade espectral detecta regiões musicais; picos da função de novidade sobre a matriz de auto-similaridade de croma (sincronizada por batida) cortam as trocas dentro delas. | Alto — HPSS, batida e croma por região |
| `energy` | Ablação de `self_similarity`: apenas o gate de energia/planaridade espectral, sem a etapa de novidade. Quantifica a contribuição isolada da auto-similaridade. | Baixo — apenas RMS e planaridade |
| `music_events` | Pipeline OSSL (arXiv:2506.12573, §3.1): separação de fontes BandIt Plus → detecção de silêncio por energia de frame (janela 20 ms, passo 20 ms) → mesclagem de gaps ≤ 1 s → filtro de duração ≥ 10 s → filtro PANNs Cnn14 (P(Music) ≥ 0,3). Requer o extra `ossl` e `MIRBENCH_MSS_DIR`. | Muito alto — separação de fontes + PANNs |
| `fixed_grid` | Grade fixa: janelas de 10 s a partir de 0, sem análise de conteúdo (nenhuma detecção de silêncio, nenhum filtro de duração). Último trecho parcial mantido. Linha de base — não decide nada, só recorta. | Nenhum |
| `gated_grid` | Grade com lacuna nos silêncios: o gate de energia/planaridade do `energy` acha as regiões de música e, dentro de cada uma, cortam-se janelas de 10 s a partir do início da região; onde não há música não há trecho. Sobra da região: janela própria se ≥ 5 s, senão absorvida pela última. Sem análise de troca de faixa. Com classificador perfeito o teto de `frame_accuracy` sobe de 0,839 (`fixed_grid`) para 0,890 (`experiments/segmentation_ablation/results/ceiling_table.md`). | Nenhum |

## Identificação

| Método | Descrição | `confidence` |
|---|---|---|
| `dejavu` | Fingerprinting acústico via [Dejavu](https://github.com/worldveil/dejavu) (constellation map + hashing). Requer MySQL — consulte `docker-compose.yml`. | `fingerprinted_confidence` do Dejavu: fração dos hashes da **faixa de referência** escolhida que casaram com o trecho, em [0, 1] (até 09/2026 usava-se o `input_confidence`, a fração dos hashes do trecho). |
| `dejavu_tuned` | `dejavu` com três constantes de fingerprint ajustadas para trilhas de jogos ([dataset-v2m](https://github.com/FelipeMarra/dataset-v2m-4-gameplay-videos-v1#tuning-dejavu)): `DEFAULT_FAN_VALUE` 15→10, `DEFAULT_AMP_MIN`→7, `PEAK_NEIGHBORHOOD_SIZE` 20→7. Mesma seleção de match (`matches[0]`, alinhamento temporal). | Idem `dejavu`. |
| `chroma` | Correlação de Pearson entre cromagramas CQT harmônicos contra o catálogo inteiro, com suporte a loop (testa múltiplas fases da referência). | Coeficiente de Pearson do candidato selecionado. |
| `encodec` | Embedding acústico via [Encodec](https://huggingface.co/facebook/encodec_32khz) (32 kHz): média temporal dos vetores contínuos do encoder (pré-quantização) dos primeiros 60 s do trecho e da referência, comparados por cosseno. Requer o extra `encodec`. | Similaridade de cosseno do candidato selecionado. |
| `imagebind` | Embedding semântico via [ImageBind](https://github.com/facebookresearch/ImageBind) (`imagebind_huge`, CC-BY-NC 4.0): 3 clipes de 2 s distribuídos ao longo do trecho (evita o colapso por embedding de segmentos longos que afeta o Encodec), comparados por cosseno. Requer o extra `imagebind`. | Similaridade de cosseno do candidato selecionado. |
| `nmfp` | Fingerprint neural ([Neural Audio FP](https://arxiv.org/pdf/2506.22661)), com o modelo `nmfp-triplet` (pré-treinado público dos autores, ~200 MB no [Zenodo](https://doi.org/10.5281/zenodo.15719945)): embeddings do trecho consultado (até 60 s) e das referências (primeiros 60 s) extraídos pelo repositório original num ambiente Conda separado; o candidato é o de maior similaridade de cosseno média alinhada no tempo. Requer o extra `nmfp`. | Similaridade de cosseno do melhor candidato. |

> `confidence` não é comparável entre métodos — cada um define sua própria escala.

**Procedência do `nmfp`.** Rodado originalmente por Felipe Marra em 04/09/2026 (commit `c088a81`), foi reproduzido exatamente com o GT original (0,8199; 0 das 746 previsões diferentes) usando o modelo público `nmfp-triplet` dos autores, treinado em FMA e não nas trilhas deste dataset. Isso descarta a hipótese de um modelo ajustado a estes jogos.

**Separação de fontes.** O pré-processamento `--source-separation cinematic` (BandIt Plus) continua disponível na CLI, mas as tabelas de resultados não o usam: as linhas `cinematic` foram medidas com o GT anterior e ficam em `results/stale_old_gt/`.

---

## Métricas

- **Segmentação**: boundary F-measure (`mir_eval.segment.detection`) com tolerâncias de 0,5 s e 3,0 s (padrão MIREX).
- **Identificação**: `segment_accuracy` — fração de trechos (por contagem) cujo rótulo previsto corresponde ao do ground truth. Medida sempre sobre as fronteiras do ground truth, isolando erros de classificação de erros de segmentação.
- **Pipeline** (`bench-pipeline`): `frame_accuracy` — fração de frames de 1 s nos quais o rótulo previsto pelo pipeline (segmentador + identificador) corresponde ao do ground truth. O GT só tem música: frames que o GT não cobre ou que nenhum trecho previsto cobre recebem o rótulo sentinela `silence.wav` (`pipeline.NO_MUSIC`, "sem música") e só acertam quando os dois lados o têm. Nenhum identificador responde "sem música".
- **Pipeline, majority-vote** (`bench-pipeline --metric majority`): `majority_vote_accuracy` — por trecho **previsto**, acerta se o rótulo previsto é o do ground truth que mais tempo ocupa dentro do trecho (soma de sobreposição). Conta por trecho, não por tempo, e perdoa fronteiras imperfeitas; **não mede a cobertura** do que o pipeline deixou de prever. É complementar à `frame_accuracy`, não substituta, e os dois números não são comparáveis. Por padrão todo trecho conta (`unknown` conta como erro). Com `--min-confidence X`, trechos `unknown` ou com `confidence < X` viram abstenções (saem do cálculo) e o resultado traz `coverage`, a fração de trechos respondidos — sem olhar a cobertura, quem responde pouco pontua alto. A escala de `confidence` varia por método, então o limiar só vale dentro de um mesmo identificador.

## Nomes das métricas: artigo e código

O artigo usa nomes que dizem o que se conta (segmentos ou segundos) e sobre o quê (só música ou o vídeo inteiro). Os nomes no código e nos JSONs não mudaram, para não quebrar resultados e caches.

| Artigo | Código / JSON | O que conta |
|---|---|---|
| Boundary F1 (0,5 s e 3 s) | `windows` em `bench_segmentation_*.json` | F1 de fronteiras (`mir_eval`) com tolerância de 0,5 s e de 3 s |
| Segment accuracy | `segment_accuracy` | fração dos segmentos anotados com a faixa certa (fronteiras anotadas) |
| Time-weighted accuracy | `paper_tables.time_accuracy`, a partir de `runs/bench_identification_*.json` | fração do tempo de música anotado com a faixa certa (fronteiras anotadas) |
| Timeline accuracy | `frame_accuracy` | fração dos segundos do vídeo (grade de 1 s) com o rótulo certo; "sem música" é um rótulo válido |
| Predicted-segment accuracy | `majority_vote_accuracy` | por trecho previsto, acerta se o rótulo é a faixa anotada que mais ocupa o trecho |
| Ceiling `A*` | `a_star` em `ceiling_table.json` | `timeline accuracy` de um classificador perfeito sobre os trechos previstos (rótulo de GT majoritário de cada trecho; o tempo sem música anotada é um rótulo) |
| Music uncovered, silence–music mixing, track mixing | `music_uncovered`, `silence_mixing`, `track_mixing` em `ceiling_table.json` | as três partes de `1 − A*` |
| Pipeline heatmap | `paper_tables.pipeline_item_accuracy`, a partir de `results/bench_pipeline_gated_grid_*.json` | `frame_accuracy` por jogo do `gated_grid` com cada identificador |
| Heatmap | `paper_tables.item_accuracy`, a partir de `results/bench_identification_*.json` | `segment_accuracy` por jogo e identificador |
| Answered-time accuracy, unanswered share (fora do paper) | `selective_accuracy`, `loss_rate` (`--metric selective`) | acerto do tempo que ficou e fração sem resposta depois do descarte por confiança; a análise saiu do paper (ver `docs/results.md`, Notas) |
