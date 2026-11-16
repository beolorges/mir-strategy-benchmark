# Resultados

Benchmark nos **19 itens** validados do dataset (`results/bench_*.json`): áudio a 44,1 kHz e primeiros 30 min de cada vídeo, com o ground truth revisado à mão. As tabelas entre marcadores HTML são geradas por código a partir de `results/` e de `experiments/segmentation_ablation/results/` (ver [reproduce.md](reproduce.md)); **não edite os números dessas tabelas**. Em todas as diferenças pareadas o IC 95% vem de bootstrap sobre os itens.

A ordem segue a pergunta que o projeto faz: quanto a **segmentação** já limita o resultado, quanto o **classificador** acerta quando a segmentação é perfeita e quanto sobra no **pipeline** completo.

## 1. Segmentação

### Qualidade das fronteiras (F1)

Boundary F-measure (`mir_eval.segment.detection`) com tolerâncias de 0,5 s e 3 s. Depende só das fronteiras do GT, não dos rótulos.

<!-- mirbench:results:segmentation -->
| Método | P@0.5s | R@0.5s | F1@0.5s | P@3s | R@3s | F1@3s |
|---|---|---|---|---|---|---|
| `energy` | 0.432 | 0.325 | 0.326 | 0.659 | 0.474 | 0.483 |
| `self_similarity` | 0.240 | 0.387 | 0.252 | 0.383 | 0.587 | 0.397 |
| `gated_grid` | 0.105 | 0.366 | 0.150 | 0.218 | 0.682 | 0.306 |
| `fixed_grid` | 0.042 | 0.108 | 0.056 | 0.178 | 0.476 | 0.239 |
<!-- /mirbench:results:segmentation -->

Pelo F1@3 s o `energy` lidera, seguido do `self_similarity`, da `gated_grid` e da `fixed_grid` (grade cega, que corta a cada 10 s sem olhar o conteúdo). O `self_similarity` **sobre-segmenta** (1.326 trechos previstos contra 729 do GT) e o `energy` sub-segmenta (376 trechos). As diferenças pareadas estão na [seção 5](#5-comparações-pareadas) e a origem de cada número na [seção 6](#6-como-cada-número-é-calculado).

### O erro que a segmentação introduz: o teto

Cada segmentador limita o que qualquer identificador consegue: se um trecho previsto mistura faixas ou cobre silêncio, o rótulo único dele erra parte do tempo mesmo com classificador perfeito. O **teto** `A*_C` mede esse limite: é a `frame_accuracy` de um oráculo que acerta o rótulo majoritário de cada trecho previsto e é obrigado a nomear uma faixa, como faz um identificador de conjunto fechado. `A*_∅` deixa o oráculo responder "sem música"; a diferença `A*_∅ − A*_C` é a margem de detecção de música. `1 − A*_C` é a perda que a segmentação introduz, e as três últimas colunas a decompõem.

<!-- mirbench:paper:ceiling -->
**Tetos com classificador perfeito** (`frame_accuracy`, média dos itens, IC 95% por bootstrap; `A*_∅` deixa o oráculo responder "sem música", `A*_C` obriga a nomear uma faixa; as três últimas colunas decompõem `1 − A*_C`, em fração da duração do item)

| Segmentador | A*_∅ | A*_C | silêncio coberto | música não coberta | mistura de faixas |
|---|---|---|---|---|---|
| `fixed_grid` | 0.912 (0.890-0.934) | 0.839 (0.746-0.898) | 0.123 | 0.000 | 0.038 |
| `gated_grid` | 0.936 (0.913-0.956) | 0.890 (0.836-0.929) | 0.073 | 0.007 | 0.030 |
| `energy` | 0.727 (0.627-0.816) | 0.693 (0.597-0.782) | 0.073 | 0.007 | 0.227 |
| `self_similarity` | 0.866 (0.826-0.905) | 0.829 (0.774-0.877) | 0.067 | 0.030 | 0.074 |
<!-- /mirbench:paper:ceiling -->

**Como o teto é calculado.** Para cada item, o segmentador produz os trechos previstos. Os de `fixed_grid` e `gated_grid` são regenerados pelo próprio harness; os de `energy` e `self_similarity` vêm do cache de features, conferido contra os resultados publicados por `python -m experiments.segmentation_ablation.run check`. O "classificador perfeito" é um oráculo que dá a cada trecho o rótulo de GT que mais tempo ocupa dentro dele (a sobreposição de uma faixa soma os pedaços do GT com o mesmo rótulo). A `frame_accuracy` é medida na grade de 1 s (ponto central de cada segundo) até o limite de áudio do item (o menor entre 1.800 s e o fim do último trecho do GT); um segundo que nenhum trecho cobre recebe "sem música" e conta como certo quando o GT também não tem música ali. `A*_∅` aceita "sem música" como resposta do oráculo e `A*_C` não (um trecho sobre silêncio recebe um rótulo que nunca bate com o GT). Os valores da tabela são médias dos itens, com IC 95% por bootstrap sobre os itens (10.000 reamostragens, semente 0).

| Coluna | O que é | Como é calculada, por item |
|---|---|---|
| `A*_∅` | Teto em que o oráculo pode responder "sem música" | `frame_accuracy` do oráculo que aceita "sem música" |
| `A*_C` | Teto em que o oráculo tem de nomear uma faixa; é o que vale para o pipeline, pois nenhum identificador responde "sem música" | `frame_accuracy` do oráculo que sempre nomeia uma faixa |
| silêncio coberto | Tempo que o pipeline rotula com uma faixa onde o GT não tem música (silêncio, efeito, diálogo) | Σ sobre os trechos de (duração do trecho − tempo de música do GT dentro dele) ÷ duração do item |
| música não coberta | Música do GT que não está em trecho nenhum; nenhum identificador a recupera | (tempo de música do GT − tempo de música dentro dos trechos) ÷ duração do item |
| mistura de faixas | Música que está em um trecho mas não na faixa majoritária dele; é o erro inevitável de dar um só rótulo a um trecho que cobre mais de uma faixa | Σ sobre os trechos de (música no trecho − música da faixa majoritária no trecho) ÷ duração do item |

As três perdas somam `1 − A*_C` com diferença de até 0,002: `A*_C` é medido na grade de 1 s e as perdas em tempo contínuo. Quando os trechos do GT se sobrepõem, uma perda pode sair levemente negativa e é levada a zero. Exemplo: uma janela de 10 s com 6 s da faixa A, 3 s da B e 1 s de silêncio perde 3 s de mistura (a B) e 1 s de silêncio coberto; o oráculo rotula A e acerta os outros 6 s. Colunas que não entraram aqui (cobre a música, pureza, trechos por item, mediana de duração) continuam em `experiments/segmentation_ablation/results/ceiling_table.md`.

- `fixed_grid` (perda 0,161): quase toda ela é silêncio coberto (0,123), porque a grade rotula tudo; cobre toda a música.
- `gated_grid` (0,110): o gate quase divide o silêncio coberto por dois (0,123 → 0,073) e perde só 0,007 de música; é o maior teto.
- `self_similarity` (0,171): é a única que perde música de forma relevante (0,030) e mistura faixas (0,074).
- `energy` (0,307): produz trechos longos (mediana de 35 s, em `ceiling_table.md`), então quase toda a perda é mistura de faixas (0,227).
- **O F1 não prediz o teto**: a grade cega tem o pior F1 e um teto acima do `self_similarity`; o `energy` tem o melhor F1 e o pior teto.

## 2. Identificação com segmentação perfeita

Cada identificador roda sobre as fronteiras do GT, o que isola o erro de classificação do erro de fronteira. `segment_accuracy` é a fração de trechos (por contagem) com o rótulo certo.

<!-- mirbench:results:identification -->
| Método | segment_accuracy |
|---|---|
| `nmfp` | 0.918 |
| `dejavu_tuned` | 0.809 |
| `dejavu` | 0.787 |
| `chroma` | 0.698 |
| `encodec` | 0.490 |
| `imagebind` | 0.371 |
<!-- /mirbench:results:identification -->

A mesma situação medida por **tempo** (`frame_accuracy` de cada identificador sobre as fronteiras do GT, média dos itens; gerada por `ceiling_table.py` a partir de `runs/bench_identification_*.json`, em `experiments/segmentation_ablation/results/ceiling_table.md`):

| Identificador | `frame_accuracy` |
|---|---|
| `nmfp` | 0,880 |
| `dejavu` | 0,858 |
| `dejavu_tuned` | 0,831 |
| `chroma` | 0,765 |
| `encodec` | 0,515 |
| `imagebind` | 0,366 |

O fingerprint neural (`nmfp`) lidera nas duas medidas, seguido do fingerprinting exato (Dejavu) e do croma. A diferença entre `dejavu` e `dejavu_tuned` é pequena e troca de sinal conforme a métrica (por contagem o ajustado vence; por tempo, o base). `encodec` e `imagebind` ficam bem atrás: reduzem cada candidato a um único vetor, por uma janela curta (60 s e três clipes de 2 s), e descartam parte da referência quando ela é mais longa que isso, o que é a norma no dataset (mediana de 71 s por faixa). A procedência do `nmfp` está em [methods-and-metrics.md](methods-and-metrics.md).

## 3. Pipelines completos

O identificador roda sobre as fronteiras que o **segmentador** produziu, então as duas etapas contribuem para o erro. `frame_accuracy` (grade de 1 s) é a métrica principal; a `majority_vote_accuracy` é por trecho previsto e não é comparável a ela (perdoa fronteiras imperfeitas e não mede a cobertura).

<!-- mirbench:results:pipeline -->
| Segmentador | Identificador | frame_accuracy |
|---|---|---|
| `gated_grid` | `nmfp` | 0.799 |
| `fixed_grid` | `nmfp` | 0.743 |
| `self_similarity` | `nmfp` | 0.721 |
| `gated_grid` | `dejavu_tuned` | 0.694 |
| `gated_grid` | `dejavu` | 0.674 |
| `fixed_grid` | `dejavu_tuned` | 0.648 |
| `self_similarity` | `dejavu_tuned` | 0.646 |
| `energy` | `dejavu_tuned` | 0.519 |
| `energy` | `nmfp` | 0.515 |
| `self_similarity` | `chroma` | 0.432 |
| `energy` | `chroma` | 0.419 |
| `gated_grid` | `encodec` | 0.352 |
| `gated_grid` | `chroma` | 0.272 |
| `gated_grid` | `imagebind` | 0.222 |
| `fixed_grid` | `chroma` | 0.201 |

**majority_vote_accuracy** (por trecho previsto; `cobertura` = fração de trechos respondidos; `limiar` = `min_confidence`, `—` = sem abstenção)

| Segmentador | Identificador | limiar | majority_vote_accuracy | cobertura |
|---|---|---|---|---|
| `gated_grid` | `nmfp` | — | 0.811 | 1.000 |
| `self_similarity` | `nmfp` | — | 0.789 | 1.000 |
| `fixed_grid` | `nmfp` | — | 0.786 | 1.000 |
| `gated_grid` | `dejavu_tuned` | — | 0.697 | 1.000 |
| `self_similarity` | `dejavu_tuned` | — | 0.688 | 1.000 |
| `fixed_grid` | `dejavu_tuned` | — | 0.687 | 1.000 |
| `gated_grid` | `dejavu` | — | 0.675 | 1.000 |
| `energy` | `nmfp` | — | 0.589 | 1.000 |
| `energy` | `dejavu_tuned` | — | 0.589 | 1.000 |
| `energy` | `chroma` | — | 0.434 | 1.000 |
| `self_similarity` | `chroma` | — | 0.329 | 1.000 |
| `gated_grid` | `encodec` | — | 0.328 | 1.000 |
| `gated_grid` | `chroma` | — | 0.238 | 1.000 |
| `fixed_grid` | `chroma` | — | 0.212 | 1.000 |
| `gated_grid` | `imagebind` | — | 0.189 | 1.000 |

**selective_accuracy** (grade de 1 s só sobre o tempo que passou pelo filtro de confiança; `perda` = fração do tempo descartada; `confiança` = confidence média do que ficou; `frame_accuracy` = a métrica padrão com o descarte; `limiar` = `min_confidence`, `—` = sem descarte)

| Segmentador | Identificador | limiar | selective_accuracy | perda | confiança | frame_accuracy |
|---|---|---|---|---|---|---|
| `gated_grid` | `nmfp` | 0.35 | 0.844 | 0.229 | 0.624 | 0.732 |
<!-- /mirbench:results:pipeline -->

- **O segmentador pesa mais que o identificador.** Com o `nmfp`: `gated_grid` 0,799, `fixed_grid` 0,743, `self_similarity` 0,721 e `energy` 0,515.
- **O pipeline fica perto do teto.** Com o `nmfp`, a razão pipeline/teto `A*_C` é 0,898 (`gated_grid`), 0,886 (`fixed_grid`), 0,870 (`self_similarity`) e 0,744 (`energy`); com segmentação perfeita o `nmfp` faz 0,880. Ou seja, quase todo o espaço que sobra entre o pipeline e 1,0 está na segmentação e no tempo sem música, não no classificador.
- **A identificação fraca desaba em janelas curtas.** Com a grade de 10 s, o `dejavu_tuned` fica em 0,648 e o `chroma` em 0,201: a correlação cromática precisa de janelas longas.
- **`gated_grid` (grade só dentro das regiões de música).** +0,056 sobre a `fixed_grid` (melhor em 15 dos 19 itens). O ganho vem de não rotular o tempo sem música; o `clock-tower` (música esparsa) contribui com +0,374 (0,506 contra 0,132) e, sem ele, a diferença média é +0,038.
- **Por que o F1 não prediz o pipeline.** O `energy` sub-segmenta e o pipeline atribui um rótulo por trecho previsto: no `simcity` (1 trecho contra 21 do GT) ele faz 0,029 contra 0,906 da grade; no `super-mario-kart` (5 contra 76), 0,046 contra 0,805. Já a grade, que não detecta silêncio, vai mal no `clock-tower` (0,132).
- **`self_similarity` e `fixed_grid` são equivalentes** (−0,022, IC de −0,096 a +0,050), embora o F1 da primeira seja bem maior. Ambos superam o `energy`.
- **`majority`:** o ranking é o mesmo, com `self_similarity` (0,789) e `fixed_grid` (0,786) empatados com o `nmfp`; a cobertura é 1,0 em todas as linhas (sem abstenção).
- O `music_events` ainda não foi medido no pipeline.

## 4. Abstenção por confiança

O pipeline pode descartar trechos inteiros cuja `confidence` fica abaixo de um limiar (`--metric selective --min-confidence X`); não há merge, e fronteiras e rótulos dos demais não mudam. O **acerto** é medido só sobre o tempo que ficou (frames mantidos certos / frames mantidos) e a **perda** é a fração do tempo sem resposta, que inclui o que o segmentador já deixava descoberto (5,6% no `gated_grid`). A escala da confiança do `nmfp` varia por jogo (mediana da confiança das janelas certas de 0,23 no `bust-a-move` a 0,91 no `simcity`), então também se testa reescalá-la por jogo (min-max) antes do corte.

<!-- mirbench:paper:min-confidence -->
**Descarte por confiança no pipeline `gated_grid` × `nmfp`** (19 itens; acerto e perda por tempo; a perda inclui o que o segmentador já deixa sem cobertura; confiança média na escala crua)

| confiança | limiar | acerto | perda | confiança média | frame_accuracy |
|---|---|---|---|---|---|
| sem filtro | — | 0.794 | 0.056 | 0.573 | 0.799 |
| raw confidence | 0.20 | 0.807 | 0.087 | 0.586 | 0.794 |
| raw confidence | 0.30 | 0.832 | 0.186 | 0.627 | 0.752 |
| raw confidence | 0.40 | 0.870 | 0.297 | 0.670 | 0.709 |
| raw confidence | 0.50 | 0.910 | 0.425 | 0.720 | 0.639 |
| raw confidence | 0.60 | 0.930 | 0.562 | 0.773 | 0.527 |
| per-game min-max | 0.20 | 0.843 | 0.160 | 0.612 | 0.783 |
| per-game min-max | 0.30 | 0.879 | 0.257 | 0.644 | 0.750 |
| per-game min-max | 0.40 | 0.912 | 0.369 | 0.685 | 0.687 |
| per-game min-max | 0.50 | 0.924 | 0.473 | 0.724 | 0.602 |
| per-game min-max | 0.60 | 0.939 | 0.585 | 0.772 | 0.507 |

**Acerto à mesma perda total** (diferença da min-max por jogo contra a confiança crua, IC 95% por bootstrap sobre os itens)

| perda | crua | min-max | diferença |
|---|---|---|---|
| 0.10 | 0.811 | 0.821 | +0.010 (-0.003 a +0.021) |
| 0.15 | 0.822 | 0.838 | +0.016 (-0.005 a +0.034) |
| 0.20 | 0.836 | 0.858 | +0.022 (-0.005 a +0.052) |
| 0.30 | 0.871 | 0.896 | +0.025 (-0.004 a +0.079) |
| 0.40 | 0.906 | 0.917 | +0.011 (-0.002 a +0.063) |
| 0.50 | 0.919 | 0.928 | +0.008 (-0.001 a +0.024) |
| 0.60 | 0.935 | 0.941 | +0.006 (-0.001 a +0.020) |

**Quanto descartar para chegar a um acerto-alvo** (perda total e horas que sobram, de 9.1 h)

| acerto-alvo | crua | min-max | min-max robusta |
|---|---|---|---|
| 0.80 | 0.066 (8.5 h) | 0.066 (8.5 h) | 0.069 (8.4 h) |
| 0.85 | 0.245 (6.8 h) | 0.178 (7.5 h) | 0.181 (7.4 h) |
| 0.90 | 0.375 (5.7 h) | 0.314 (6.2 h) | 0.303 (6.3 h) |
| 0.95 | 0.870 (1.2 h) | 0.763 (2.1 h) | 0.704 (2.7 h) |
<!-- /mirbench:paper:min-confidence -->

- **O acerto do que fica sobe, a `frame_accuracy` não.** Com o `gated_grid` × `nmfp`, o acerto vai de 0,794 para 0,832 (perda 18,6%) em X = 0,30 e 0,870 (perda 29,7%) em X = 0,40, mas a `frame_accuracy` cai (0,799 → 0,752 → 0,709), porque o tempo descartado vira "sem música". No melhor limiar da própria amostra (o máximo da curva, portanto otimista) ela só chega a 0,804, e com validação deixando um item de fora fica −0,016 (IC de −0,049 a +0,000).
- **Normalizar por jogo ajuda pouco.** Para chegar a 0,90 de acerto, a confiança crua exige descartar 37,5% do tempo e a min-max 31,4% (ficam 6,2 h de 9,1 h). Mas na mesma perda a diferença é de +0,010 a +0,025 entre 10% e 30%, e **todos os ICs incluem zero**.
- **Só vale com `nmfp` e boa segmentação.** A tabela abaixo cobre os 10 pipelines.

<!-- mirbench:paper:min-confidence-all -->
**Descarte por confiança em todos os pipelines** (acerto do tempo mantido, por tempo; sem corte = nada descartado por confiança; perda 0,30 compara a confiança crua com a min-max por jogo; as duas últimas colunas são a perda necessária com a min-max para chegar a 0,85 e 0,90 de acerto, e as horas que sobram; `--` = o alvo nunca é atingido)

| segmentador | identificador | acerto sem corte | perda sem corte | acerto cru @0,30 | acerto min-max @0,30 | perda p/ 0,85 | perda p/ 0,90 |
|---|---|---|---|---|---|---|---|
| `gated_grid` | `nmfp` | 0.794 | 0.056 | 0.871 | 0.896 | 0.178 (7.5 h) | 0.314 (6.2 h) |
| `fixed_grid` | `nmfp` | 0.744 | 0.000 | 0.842 | 0.866 | 0.261 (6.7 h) | 0.432 (5.1 h) |
| `self_similarity` | `nmfp` | 0.724 | 0.085 | 0.756 | 0.790 | 0.466 (4.8 h) | 0.691 (2.8 h) |
| `gated_grid` | `dejavu_tuned` | 0.683 | 0.056 | 0.788 | 0.718 | -- | -- |
| `gated_grid` | `dejavu` | 0.662 | 0.056 | 0.775 | 0.732 | -- | -- |
| `fixed_grid` | `dejavu_tuned` | 0.650 | 0.000 | 0.780 | 0.710 | -- | -- |
| `self_similarity` | `dejavu_tuned` | 0.644 | 0.085 | 0.696 | 0.672 | -- | -- |
| `energy` | `dejavu_tuned` | 0.495 | 0.056 | 0.492 | 0.513 | -- | -- |
| `energy` | `nmfp` | 0.489 | 0.056 | 0.547 | 0.545 | -- | -- |
| `self_similarity` | `chroma` | 0.414 | 0.085 | 0.470 | 0.483 | -- | -- |
| `energy` | `chroma` | 0.394 | 0.056 | 0.501 | 0.460 | -- | -- |
| `gated_grid` | `encodec` | 0.317 | 0.059 | 0.404 | 0.384 | -- | -- |
| `gated_grid` | `chroma` | 0.236 | 0.056 | 0.286 | 0.289 | -- | -- |
| `fixed_grid` | `chroma` | 0.202 | 0.000 | 0.259 | 0.260 | -- | -- |
| `gated_grid` | `imagebind` | 0.183 | 0.056 | 0.177 | 0.201 | -- | -- |
<!-- /mirbench:paper:min-confidence-all -->

Para 0,90 de acerto é preciso descartar 31,4% do tempo com `gated_grid` × `nmfp`, 43,2% com `fixed_grid` × `nmfp` e 69,1% com `self_similarity` × `nmfp`. Com `dejavu_tuned`, `chroma` ou `energy` o acerto não chega a 0,85 com a min-max, e com a confiança crua só ao descartar mais de 96% do tempo; no `dejavu_tuned` sobre a grade a min-max chega a ser pior que a confiança crua (0,710 contra 0,780 em 0,30). A `frame_accuracy` só melhora nas grades cegas com identificador fraco, em que descartar janelas sem música ajuda (`fixed_grid` × `dejavu_tuned` 0,648 → 0,691 com a min-max; `fixed_grid` × `chroma` 0,201 → 0,237 com a confiança crua). Os arquivos por pipeline estão em `experiments/segmentation_ablation/results/confidence_normalization_<segmentador>_<identificador>.{md,json}`.

## 5. Comparações pareadas

Cada linha é a diferença `A − B` na mesma métrica, calculada item a item nos itens que os dois métodos têm em comum (19, salvo indicação). Os valores por item vêm de `results/bench_*.json` e a tabela é gerada por `experiments/segmentation_ablation/paired_comparisons.py` (via `paper_tables`). O IC 95% é por bootstrap sobre os itens (10.000 reamostragens, semente 0, `evaluate.paired_bootstrap_ci`). "A favor / contra" conta os itens em que A é melhor / pior que B; empates não entram.

<!-- mirbench:paper:paired -->
| Medida | Contexto | Comparação (A − B) | Diferença | IC 95% | a favor / contra |
|---|---|---|---|---|---|
| F1@3 s | — | `energy` − `fixed_grid` | +0,244 | +0,106 a +0,382 | 14 / 5 |
| F1@3 s | — | `self_similarity` − `fixed_grid` | +0,158 | +0,107 a +0,209 | 18 / 1 |
| F1@3 s | — | `energy` − `self_similarity` | +0,086 | −0,013 a +0,186 | 12 / 7 |
| F1@3 s | — | `gated_grid` − `fixed_grid` | +0,067 | +0,035 a +0,103 | 15 / 4 |
| A*_C | — | `gated_grid` − `fixed_grid` | +0,051 | +0,021 a +0,094 | 17 / 2 |
| A*_C | — | `gated_grid` − `self_similarity` | +0,061 | +0,037 a +0,088 | 17 / 2 |
| A*_C | — | `fixed_grid` − `self_similarity` | +0,010 | −0,048 a +0,059 | 10 / 9 |
| A*_C | — | `fixed_grid` − `energy` | +0,146 | +0,046 a +0,249 | 13 / 6 |
| A*_C | — | `self_similarity` − `energy` | +0,136 | +0,071 a +0,209 | 15 / 4 |
| segment_accuracy | — | `nmfp` − `dejavu_tuned` | +0,109 | +0,045 a +0,191 | 14 / 4 |
| segment_accuracy | — | `nmfp` − `dejavu` | +0,131 | +0,058 a +0,227 | 14 / 2 |
| segment_accuracy | — | `dejavu_tuned` − `dejavu` | +0,022 | −0,021 a +0,055 | 13 / 2 |
| segment_accuracy | — | `dejavu_tuned` − `chroma` | +0,111 | +0,010 a +0,192 | 15 / 3 |
| segment_accuracy | — | `dejavu` − `chroma` | +0,088 | −0,029 a +0,194 | 14 / 5 |
| segment_accuracy | — | `chroma` − `encodec` | +0,208 | +0,076 a +0,349 | 16 / 3 |
| frame_accuracy | com `nmfp` | `gated_grid` − `fixed_grid` | +0,056 | +0,022 a +0,102 | 15 / 4 |
| frame_accuracy | com `nmfp` | `gated_grid` − `self_similarity` | +0,078 | +0,034 a +0,130 | 15 / 4 |
| frame_accuracy | com `nmfp` | `self_similarity` − `fixed_grid` | −0,022 | −0,096 a +0,050 | 8 / 10 |
| frame_accuracy | com `nmfp` | `self_similarity` − `energy` | +0,206 | +0,120 a +0,298 | 15 / 3 |
| frame_accuracy | com `nmfp` | `fixed_grid` − `energy` | +0,228 | +0,092 a +0,372 | 14 / 5 |
| frame_accuracy | com `dejavu_tuned` | `self_similarity` − `fixed_grid` | −0,002 | −0,069 a +0,067 | 8 / 11 |
| frame_accuracy | com `dejavu_tuned` | `self_similarity` − `energy` | +0,127 | +0,051 a +0,202 | 14 / 4 |
| frame_accuracy | com `chroma` | `self_similarity` − `fixed_grid` | +0,231 | +0,175 a +0,290 | 19 / 0 |
| frame_accuracy | com `chroma` | `self_similarity` − `energy` | +0,013 | −0,074 a +0,108 | 8 / 11 |
| frame_accuracy | sobre `fixed_grid` | `nmfp` − `dejavu_tuned` | +0,095 | +0,023 a +0,183 | 13 / 6 |
| frame_accuracy | sobre `self_similarity` | `nmfp` − `dejavu_tuned` | +0,075 | −0,003 a +0,158 | 13 / 6 |
| frame_accuracy | sobre `energy` | `nmfp` − `dejavu_tuned` | −0,004 | −0,080 a +0,066 | 10 / 8 |
| frame_accuracy | sobre `gated_grid` | `nmfp` − `dejavu_tuned` | +0,105 | +0,028 a +0,198 | 13 / 6 |
| frame_accuracy | sobre `gated_grid` | `nmfp` − `dejavu` | +0,125 | +0,040 a +0,231 | 14 / 5 |
| frame_accuracy | sobre `gated_grid` | `dejavu_tuned` − `dejavu` | +0,020 | +0,003 a +0,040 | 13 / 3 |
| frame_accuracy | sobre `gated_grid` | `dejavu_tuned` − `encodec` | +0,342 | +0,232 a +0,454 | 17 / 2 |
| frame_accuracy | sobre `gated_grid` | `encodec` − `chroma` | +0,080 | −0,043 a +0,198 | 11 / 8 |
| frame_accuracy | sobre `gated_grid` | `encodec` − `imagebind` | +0,129 | +0,023 a +0,231 | 12 / 6 |
| frame_accuracy | sobre `fixed_grid` | `nmfp` − `chroma` | +0,543 | +0,475 a +0,605 | 19 / 0 |
| frame_accuracy | sobre `self_similarity` | `nmfp` − `chroma` | +0,290 | +0,212 a +0,364 | 18 / 1 |
| frame_accuracy | sobre `energy` | `nmfp` − `chroma` | +0,097 | +0,034 a +0,166 | 14 / 5 |
| majority_vote_accuracy | com `nmfp` | `self_similarity` − `fixed_grid` | +0,003 | −0,040 a +0,042 | 10 / 9 |
| majority_vote_accuracy | com `nmfp` | `fixed_grid` − `energy` | +0,198 | +0,081 a +0,335 | 15 / 4 |
| majority_vote_accuracy | sobre `self_similarity` | `nmfp` − `dejavu_tuned` | +0,102 | +0,014 a +0,203 | 11 / 7 |
| majority_vote_accuracy | sobre `fixed_grid` | `nmfp` − `dejavu_tuned` | +0,100 | +0,025 a +0,190 | 13 / 6 |
| majority_vote_accuracy | sobre `energy` | `nmfp` − `dejavu_tuned` | +0,000 | −0,140 a +0,097 | 11 / 4 |

(Itens por comparação: até 19.)
<!-- /mirbench:paper:paired -->

## 6. Como cada número é calculado

Tudo parte de `results/` e `runs/` (gerados pelos comandos `mirbench`) e dos arquivos de `experiments/segmentation_ablation/results/`. Comandos completos em [reproduce.md](reproduce.md).

| Número | Script | Entrada | Saída |
|---|---|---|---|
| F1@0,5 s e F1@3 s | `mirbench bench-segmentation` (`mir_eval.segment.detection`) | vídeo e GT | `results/bench_segmentation_<método>.json` |
| `segment_accuracy` | `mirbench bench-identification` (sobre as fronteiras do GT) | vídeo, catálogo e GT | `results/bench_identification_<método>.json` e `runs/` (detalhe por segmento) |
| Pipeline: `frame_accuracy`, `majority_vote_accuracy`, `selective_accuracy` | `mirbench bench-pipeline` (`--metric`, `--runs-dir`) | idem | `results/bench_pipeline_<seg>_<id>[_majority\|_selective].json` e `runs/<seg>_<id>.json` |
| Tetos `A*_∅` e `A*_C`, decomposição da perda | `ceiling_table.py`, depois `paper_tables.py` | GT e trechos previstos (cache de features do harness) | `ceiling_table.{md,json}`; a decomposição é feita pelo `paper_tables.py` |
| `frame_accuracy` com as fronteiras do GT (tabela por tempo da seção 2) e razão pipeline/teto | `ceiling_table.py` | `runs/bench_identification_*.json` e `results/bench_pipeline_*.json` | `ceiling_table.md` |
| Abstenção: acerto, perda, perda por acerto-alvo, acerto à mesma perda | `confidence_normalization.py --detail runs/<seg>_<id>.json`, depois `paper_tables.py` | detalhe por trecho do pipeline | `confidence_normalization_<seg>_<id>.{md,json}` |
| AUC da confiança e validação deixando um item de fora | `confidence_discard.py` | `runs/gated_grid_nmfp.json` | `confidence_discard_gated_grid_nmfp.md` |
| Diferenças pareadas (seção 5) | `paired_comparisons.py`, via `paper_tables.py` | `results/bench_*.json` e `ceiling_table.json` (para `A*_C`) | bloco da seção 5 |
| Contagem de trechos (729 no GT, 1.326 e 376 previstos) | soma de `gt_segments` e `pred_segments` | `results/bench_segmentation_*.json` | sem script próprio |
| Exemplos por item (`clock-tower`, `simcity`, `super-mario-kart`; "sem o `clock-tower`") | leitura de `items[<item>].frame_accuracy` | `results/bench_pipeline_*.json` | sem script próprio |
| Máximo da `frame_accuracy` com descarte ("melhor limiar da própria amostra") | máximo de `curves[...].frame_accuracy` | `confidence_normalization_<seg>_<id>.json` | sem script próprio |
| Mediana da confiança dos acertos por jogo | mediana do campo `confidence` dos segmentos com `correct: true`, por jogo | `runs/gated_grid_nmfp.json` | sem script próprio |

Verificação: o `ceiling_table.json` versionado foi regenerado do zero em 16/11/2026 com `ceiling_table.py` e saiu idêntico.

## Notas

- **Ground truth.** Foi revisado à mão, ouvindo os vídeos, a partir dos trechos que nenhum identificador acertava (lista em `docs/gt_revision/`). Não foram revisados `doom`, `f-zero`, `jurassic-park`, `clock-tower` e `street-fighter-ii`. O `harvest-moon` está fora (GT incorreto; pasta em `dataset\_excluded`) até ser refeito. Resultados de versões anteriores (20 itens, GT original) não são comparáveis aos daqui.
- **Revisar o GT não exige rodar de novo.** Segmentadores e identificadores nunca veem o GT; `mirbench rescore` repontua as predições gravadas em `runs/` (ver [reproduce.md](reproduce.md)). Só uma mudança de **fronteiras** do GT pede reclassificar aquele item.
- **Separação de fontes.** Não há resultados com separação de fontes nas tabelas: as linhas `cinematic` foram medidas com o GT anterior e ficam em `results/stale_old_gt/` e `runs/stale_old_gt/`.
- **`runs/`** guarda o detalhe por segmento (`gt`, `pred`, `correct`, `confidence`) das rodadas de identificação e de pipeline; `results/` é o resumo que alimenta as tabelas.
