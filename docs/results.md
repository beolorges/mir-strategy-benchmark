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

Pelo F1@3 s o `energy` lidera, seguido do `self_similarity`, da `gated_grid` e da `fixed_grid` (grade cega, que corta a cada 10 s sem olhar o conteúdo). O `self_similarity` **sobre-segmenta** (1.326 trechos previstos contra 729 do GT) e o `energy` sub-segmenta (376 trechos). As diferenças pareadas estão na [seção 5](#5-comparações-pareadas).

### O erro que a segmentação introduz: o teto

Cada segmentador limita o que qualquer identificador consegue: se um trecho previsto mistura faixas ou cobre silêncio, o rótulo único dele erra parte do tempo mesmo com classificador perfeito. O **teto** `A*_C` mede esse limite: é a `frame_accuracy` de um oráculo que acerta o rótulo majoritário de cada trecho previsto e é obrigado a nomear uma faixa, como faz um identificador de conjunto fechado. `A*_∅` deixa o oráculo responder "sem música"; a diferença `A*_∅ − A*_C` é a margem de detecção de música. `1 − A*_C` é a perda que a segmentação introduz.

<!-- mirbench:paper:ceiling -->
**Tetos com classificador perfeito** (`frame_accuracy`, média dos itens, IC 95% por bootstrap; `A*_∅` deixa o oráculo responder "sem música", `A*_C` obriga a nomear uma faixa)

| Segmentador | A*_∅ | A*_C | cobre a música | silêncio coberto | pureza | trechos/item |
|---|---|---|---|---|---|---|
| `fixed_grid` | 0.912 (0.890-0.934) | 0.839 (0.746-0.898) | 1.000 | 0.121 | 0.957 | 171.9 |
| `gated_grid` | 0.936 (0.913-0.956) | 0.890 (0.836-0.929) | 0.992 | 0.072 | 0.966 | 162.9 |
| `energy` | 0.727 (0.627-0.816) | 0.693 (0.597-0.782) | 0.992 | 0.072 | 0.737 | 19.8 |
| `self_similarity` | 0.866 (0.826-0.905) | 0.829 (0.774-0.877) | 0.966 | 0.066 | 0.912 | 69.8 |
<!-- /mirbench:paper:ceiling -->

**O que cada coluna é.** O "classificador perfeito" é um oráculo que dá a cada trecho previsto o rótulo de GT que mais tempo ocupa dentro dele. Os dois tetos são `frame_accuracy` (grade de 1 s); um frame que nenhum trecho previsto cobre recebe "sem música" e conta como certo quando o GT também não tem música ali.

| Coluna | O que é |
|---|---|
| `A*_∅` | Teto em que o oráculo **pode** responder "sem música" quando o trecho não toca nenhuma faixa do GT. Um trecho sobre silêncio puro acerta. |
| `A*_C` | Teto em que o oráculo **tem de nomear uma faixa** em todo trecho, como faz um identificador de conjunto fechado (nenhum dos seis responde "sem música"). Um trecho sobre silêncio puro sempre erra. É o teto que vale para o pipeline. |
| `A*_∅ − A*_C` | Margem de detecção de música: o que se ganharia sabendo quais trechos previstos não têm música. |
| cobre a música | Fração do tempo de música anotada no GT que cai dentro de algum trecho previsto. 1,000 = nenhuma música ficou sem trecho; abaixo disso, o segmentador perdeu música e nenhum identificador a recupera. |
| silêncio coberto | Fração da duração do item que está dentro de trechos previstos mas **sem música** no GT (silêncio, efeito sonoro, diálogo). É tempo que o pipeline rotula com uma faixa e erra. |
| pureza | Dentro dos trechos previstos, fração do tempo de música que pertence à faixa **majoritária** do trecho. 1,000 = nenhum trecho mistura faixas; o resto é erro inevitável de dar um só rótulo a um trecho que cobre mais de uma faixa. |
| trechos/item | Número médio de trechos previstos por item (o GT tem cerca de 38). Mede a granularidade: ~172 na grade de 10 s, ~20 no `energy`. |

`A*_∅`, `A*_C` e a razão com o pipeline são médias dos itens; "cobre a música", "silêncio coberto" e "pureza" somam o tempo de todos os itens. Aproximadamente, `1 − A*_C` ≈ silêncio coberto + música não coberta + (1 − pureza) × música coberta. Na `fixed_grid`: 0,121 + 0 + ~0,04 ≈ 0,16, que é `1 − 0,839`.

- `gated_grid` tem o maior teto: cobre 99,2% da música e deixa só 7,2% do tempo de silêncio coberto.
- `fixed_grid` cobre toda a música, mas rotula com alguma faixa todo o silêncio (12,1% do tempo).
- `self_similarity` perde música (cobre 96,6%) e mistura faixas (pureza 0,912).
- `energy` produz trechos longos (mediana de 35 s; 63% da música está em trechos com 2 ou mais faixas), então a pureza cai para 0,737.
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

A mesma situação medida por **tempo** (`frame_accuracy` com as fronteiras do GT como segmentação; fonte: `experiments/segmentation_ablation/results/ceiling_table.md`):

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
| `fixed_grid` | `dejavu_tuned` | 0.648 |
| `self_similarity` | `dejavu_tuned` | 0.646 |
| `energy` | `dejavu_tuned` | 0.519 |
| `energy` | `nmfp` | 0.515 |
| `self_similarity` | `chroma` | 0.432 |
| `energy` | `chroma` | 0.419 |
| `fixed_grid` | `chroma` | 0.201 |

**majority_vote_accuracy** (por trecho previsto; `cobertura` = fração de trechos respondidos; `limiar` = `min_confidence`, `—` = sem abstenção)

| Segmentador | Identificador | limiar | majority_vote_accuracy | cobertura |
|---|---|---|---|---|
| `gated_grid` | `nmfp` | — | 0.811 | 1.000 |
| `self_similarity` | `nmfp` | — | 0.789 | 1.000 |
| `fixed_grid` | `nmfp` | — | 0.786 | 1.000 |
| `self_similarity` | `dejavu_tuned` | — | 0.688 | 1.000 |
| `fixed_grid` | `dejavu_tuned` | — | 0.687 | 1.000 |
| `energy` | `nmfp` | — | 0.589 | 1.000 |
| `energy` | `dejavu_tuned` | — | 0.589 | 1.000 |
| `energy` | `chroma` | — | 0.434 | 1.000 |
| `self_similarity` | `chroma` | — | 0.329 | 1.000 |
| `fixed_grid` | `chroma` | — | 0.212 | 1.000 |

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
- **`self_similarity` e `fixed_grid` são equivalentes** (−0,022, IC de −0,096 a +0,053), embora o F1 da primeira seja bem maior. Ambos superam o `energy`.
- **`majority`:** o ranking é o mesmo, com `self_similarity` (0,789) e `fixed_grid` (0,786) empatados com o `nmfp`; a cobertura é 1,0 em todas as linhas (sem abstenção).
- O `music_events` ainda não foi medido no pipeline.

## 4. Abstenção por confiança

O pipeline pode descartar trechos inteiros cuja `confidence` fica abaixo de um limiar (`--metric selective --min-confidence X`); não há merge, e fronteiras e rótulos dos demais não mudam. O **acerto** é medido só sobre o tempo que ficou (frames mantidos certos / frames mantidos) e a **perda** é a fração do tempo sem resposta, que inclui o que o segmentador já deixava descoberto (5,6% no `gated_grid`). A escala da confiança do `nmfp` varia por jogo (mediana dos acertos de 0,17 no `bust-a-move` a 0,88 no `simcity`), então também se testa reescalá-la por jogo (min-max) antes do corte.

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

- **O acerto do que fica sobe, a `frame_accuracy` não.** Com o `gated_grid` × `nmfp`, o acerto vai de 0,794 para 0,832 (perda 18,6%) em X = 0,30 e 0,870 (perda 29,7%) em X = 0,40, mas a `frame_accuracy` cai (0,799 → 0,752 → 0,709), porque o tempo descartado vira "sem música". No melhor limiar da própria amostra ela só chega a 0,804, e com validação deixando um item de fora fica −0,016 (IC de −0,049 a +0,000).
- **Normalizar por jogo ajuda pouco.** Para chegar a 0,90 de acerto, a confiança crua exige descartar 37,5% do tempo e a min-max 31,4% (ficam 6,2 h de 9,1 h). Mas na mesma perda a diferença é de +0,010 a +0,025 entre 10% e 30%, e **todos os ICs incluem zero**.
- **Só vale com `nmfp` e boa segmentação.** A tabela abaixo cobre os 10 pipelines.

<!-- mirbench:paper:min-confidence-all -->
**Descarte por confiança em todos os pipelines** (acerto do tempo mantido, por tempo; sem corte = nada descartado por confiança; perda 0,30 compara a confiança crua com a min-max por jogo; as duas últimas colunas são a perda necessária com a min-max para chegar a 0,85 e 0,90 de acerto, e as horas que sobram; `--` = o alvo nunca é atingido)

| segmentador | identificador | acerto sem corte | perda sem corte | acerto cru @0,30 | acerto min-max @0,30 | perda p/ 0,85 | perda p/ 0,90 |
|---|---|---|---|---|---|---|---|
| `gated_grid` | `nmfp` | 0.794 | 0.056 | 0.871 | 0.896 | 0.178 (7.5 h) | 0.314 (6.2 h) |
| `fixed_grid` | `nmfp` | 0.744 | 0.000 | 0.842 | 0.866 | 0.261 (6.7 h) | 0.432 (5.1 h) |
| `self_similarity` | `nmfp` | 0.724 | 0.085 | 0.756 | 0.790 | 0.466 (4.8 h) | 0.691 (2.8 h) |
| `fixed_grid` | `dejavu_tuned` | 0.650 | 0.000 | 0.780 | 0.710 | -- | -- |
| `self_similarity` | `dejavu_tuned` | 0.644 | 0.085 | 0.696 | 0.672 | -- | -- |
| `energy` | `dejavu_tuned` | 0.495 | 0.056 | 0.492 | 0.513 | -- | -- |
| `energy` | `nmfp` | 0.489 | 0.056 | 0.547 | 0.545 | -- | -- |
| `self_similarity` | `chroma` | 0.414 | 0.085 | 0.470 | 0.483 | -- | -- |
| `energy` | `chroma` | 0.394 | 0.056 | 0.501 | 0.460 | -- | -- |
| `fixed_grid` | `chroma` | 0.202 | 0.000 | 0.259 | 0.260 | -- | -- |
<!-- /mirbench:paper:min-confidence-all -->

Para 0,90 de acerto é preciso descartar 31,4% do tempo com `gated_grid` × `nmfp`, 43,2% com `fixed_grid` × `nmfp` e 69,1% com `self_similarity` × `nmfp`. Com `dejavu_tuned`, `chroma` ou `energy` o acerto não chega a 0,85 em perda nenhuma, e no `dejavu_tuned` sobre a grade a min-max chega a ser pior que a confiança crua (0,710 contra 0,780 em 0,30). A `frame_accuracy` só melhora nas grades cegas com identificador fraco, em que descartar janelas sem música ajuda (`fixed_grid` × `dejavu_tuned` 0,648 → 0,691 com a min-max; `fixed_grid` × `chroma` 0,201 → 0,237 com a confiança crua). Os arquivos por pipeline estão em `experiments/segmentation_ablation/results/confidence_normalization_<segmentador>_<identificador>.{md,json}`.

## 5. Comparações pareadas

Diferença `A − B` com IC 95% por bootstrap sobre os itens; "a favor / contra" conta os itens em que A é melhor / pior que B. `—`: contagem não registrada.

| Medida | Comparação (A − B) | Diferença | IC 95% | a favor / contra |
|---|---|---|---|---|
| F1@3 s | `energy` − `fixed_grid` | +0,244 | +0,106 a +0,382 | 14 / — |
| F1@3 s | `self_similarity` − `fixed_grid` | +0,158 | +0,107 a +0,212 | 18 / 1 |
| F1@3 s | `energy` − `self_similarity` | +0,086 | −0,013 a +0,189 | 12 / 7 |
| F1@3 s | `gated_grid` − `fixed_grid` | +0,067 | +0,035 a +0,103 | 15 / 4 |
| `segment_accuracy` | `nmfp` − `dejavu_tuned` | +0,109 | +0,045 a +0,188 | 14 / 4 |
| `segment_accuracy` | `nmfp` − `dejavu` | +0,131 | +0,058 a +0,226 | — |
| `segment_accuracy` | `dejavu_tuned` − `dejavu` | +0,022 | −0,021 a +0,054 | 13 / 2 |
| `segment_accuracy` | `dejavu_tuned` − `chroma` | +0,111 | +0,012 a +0,191 | — |
| `segment_accuracy` | `dejavu` − `chroma` | +0,088 | −0,026 a +0,192 | — |
| `segment_accuracy` | `chroma` − `encodec` | +0,208 | +0,078 a +0,349 | — |
| `frame_accuracy`, `nmfp` | `gated_grid` − `fixed_grid` | +0,056 | +0,021 a +0,101 | 15 / 4 |
| `frame_accuracy`, `nmfp` | `gated_grid` − `self_similarity` | +0,078 | +0,033 a +0,130 | — |
| `frame_accuracy`, `nmfp` | `self_similarity` − `fixed_grid` | −0,022 | −0,096 a +0,053 | — |
| `frame_accuracy`, `nmfp` | `self_similarity` − `energy` | +0,206 | +0,121 a +0,298 | — |
| `frame_accuracy`, `nmfp` | `fixed_grid` − `energy` | +0,228 | +0,092 a +0,372 | 14 / — |
| `frame_accuracy`, `dejavu_tuned` | `self_similarity` − `fixed_grid` | −0,002 | −0,068 a +0,070 | — |
| `frame_accuracy`, `dejavu_tuned` | `self_similarity` − `energy` | +0,127 | +0,050 a +0,201 | — |
| `frame_accuracy`, `chroma` | `self_similarity` − `fixed_grid` | +0,231 | +0,176 a +0,289 | — |
| `frame_accuracy`, `chroma` | `self_similarity` − `energy` | +0,013 | −0,072 a +0,109 | — |
| `frame_accuracy`, sobre `fixed_grid` | `nmfp` − `dejavu_tuned` | +0,095 | +0,025 a +0,185 | 13 / 6 |
| `frame_accuracy`, sobre `self_similarity` | `nmfp` − `dejavu_tuned` | +0,075 | −0,002 a +0,159 | — |
| `frame_accuracy`, sobre `energy` | `nmfp` − `dejavu_tuned` | −0,004 | −0,078 a +0,065 | — |
| `frame_accuracy`, sobre `fixed_grid` | `nmfp` − `chroma` | +0,543 | — | 19 / 0 |
| `frame_accuracy`, sobre `self_similarity` | `nmfp` − `chroma` | +0,290 | +0,212 a +0,364 | — |
| `frame_accuracy`, sobre `energy` | `nmfp` − `chroma` | +0,097 | +0,034 a +0,166 | — |
| `majority_vote_accuracy`, `nmfp` | `self_similarity` − `fixed_grid` | +0,003 | −0,039 a +0,042 | — |
| `majority_vote_accuracy`, `nmfp` | `fixed_grid` − `energy` | +0,198 | +0,081 a +0,331 | — |
| `majority_vote_accuracy`, sobre `self_similarity` | `nmfp` − `dejavu_tuned` | +0,102 | +0,016 a +0,204 | — |
| `majority_vote_accuracy`, sobre `fixed_grid` | `nmfp` − `dejavu_tuned` | +0,100 | +0,025 a +0,191 | — |
| `majority_vote_accuracy`, sobre `energy` | `nmfp` − `dejavu_tuned` | +0,000 | −0,141 a +0,098 | — |

## Notas

- **Ground truth.** Foi revisado à mão, ouvindo os vídeos, a partir dos trechos que nenhum identificador acertava (lista em `docs/gt_revision/`). Não foram revisados `doom`, `f-zero`, `jurassic-park`, `clock-tower` e `street-fighter-ii`. O `harvest-moon` está fora (GT incorreto; pasta em `dataset\_excluded`) até ser refeito. Resultados de versões anteriores (20 itens, GT original) não são comparáveis aos daqui.
- **Revisar o GT não exige rodar de novo.** Segmentadores e identificadores nunca veem o GT; `mirbench rescore` repontua as predições gravadas em `runs/` (ver [reproduce.md](reproduce.md)). Só uma mudança de **fronteiras** do GT pede reclassificar aquele item.
- **Separação de fontes.** Não há resultados com separação de fontes nas tabelas: as linhas `cinematic` foram medidas com o GT anterior e ficam em `results/stale_old_gt/` e `runs/stale_old_gt/`.
- **`runs/`** guarda o detalhe por segmento (`gt`, `pred`, `correct`, `confidence`) das rodadas de identificação e de pipeline; `results/` é o resumo que alimenta as tabelas.
