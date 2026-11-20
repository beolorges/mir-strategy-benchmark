# Normalização da confiança por jogo: gated_grid_encodec

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.327 | 0.091 | 0.320 | 0.090 | 0.002–0.511 | 0.866 | 0.351 | 0.956 |
| min-max por jogo | 0.343 | 0.146 | 0.327 | 0.144 | 0.019–0.439 | 0.886 | 0.349 | 0.898 |
| min-max robusta (p5–p95) | 0.362 | 0.258 | 0.338 | 0.257 | 0.112–0.489 | 0.900 | 0.327 | 0.776 |
| ranking por jogo | 0.336 | 0.342 | 0.335 | 0.343 | 0.302–0.571 | 0.875 | 0.288 | 0.671 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.330 | 0.328 (-0.002; -0.006 a +0.002) | 0.322 (-0.007; -0.016 a -0.000) | 0.322 (-0.008; -0.019 a -0.000) |
| 0.15 | 0.346 | 0.344 (-0.002; -0.013 a +0.007) | 0.335 (-0.011; -0.024 a +0.000) | 0.326 (-0.020; -0.037 a -0.004) |
| 0.20 | 0.358 | 0.360 (+0.002; -0.023 a +0.014) | 0.348 (-0.010; -0.038 a +0.006) | 0.330 (-0.028; -0.057 a -0.007) |
| 0.30 | 0.404 | 0.384 (-0.020; -0.036 a +0.017) | 0.375 (-0.030; -0.055 a +0.012) | 0.336 (-0.068; -0.100 a -0.015) |
| 0.40 | 0.429 | 0.405 (-0.025; -0.054 a +0.017) | 0.397 (-0.033; -0.071 a +0.009) | 0.340 (-0.090; -0.138 a -0.024) |
| 0.50 | 0.445 | 0.416 (-0.030; -0.082 a +0.023) | 0.396 (-0.049; -0.095 a +0.002) | 0.349 (-0.097; -0.163 a -0.019) |
| 0.60 | 0.462 | 0.420 (-0.042; -0.111 a +0.028) | 0.398 (-0.064; -0.125 a +0.004) | 0.364 (-0.098; -0.175 a -0.007) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | — | — | — | — |
| 0.85 | — | — | — | — |
| 0.90 | — | — | — | — |
| 0.95 | — | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | — | — | — | — |
| 0.85 | — | — | — | — |
| 0.90 | — | — | — | — |
| 0.95 | — | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 0.051 | 0.073 | 0.343 | 0.338 |
| capcoms-soccer-shootout | 0.511 | 0.439 | 0.489 | 0.306 |
| chrono-trigger | 0.160 | 0.183 | 0.217 | 0.412 |
| clock-tower | 0.382 | 0.388 | 0.421 | 0.571 |
| donkey-kong-country | 0.004 | 0.049 | 0.126 | 0.303 |
| doom | 0.010 | 0.021 | 0.277 | 0.311 |
| f-zero | 0.116 | 0.321 | 0.338 | 0.316 |
| final-fantasy-iv | 0.076 | 0.121 | 0.187 | 0.354 |
| front-mission-gun-hazard | 0.048 | 0.087 | 0.159 | 0.334 |
| jurassic-park | 0.026 | 0.202 | 0.461 | 0.321 |
| legend-of-zelda-the-a-link-to-the-past | 0.008 | 0.024 | 0.112 | 0.309 |
| mortal-kombat | 0.106 | 0.149 | 0.389 | 0.381 |
| simcity | 0.003 | 0.019 | 0.183 | 0.306 |
| star-fox | 0.052 | 0.421 | 0.449 | 0.331 |
| street-fighter-ii | 0.035 | 0.055 | 0.144 | 0.332 |
| super-mario-kart | 0.002 | 0.024 | 0.119 | 0.302 |
| super-mario-world | 0.025 | 0.053 | 0.154 | 0.318 |
| super-metroid | 0.032 | 0.048 | 0.114 | 0.326 |
| tetris-attack | 0.057 | 0.063 | 0.206 | 0.343 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| tetris-attack | 0.771 | 0.771 | 0.770 | 0.94 |
| street-fighter-ii | 0.597 | 0.597 | 0.610 | 0.94 |
| donkey-kong-country | 0.603 | 0.603 | 0.607 | 0.95 |
| front-mission-gun-hazard | 0.595 | 0.595 | 0.602 | 0.91 |
| simcity | 0.582 | 0.582 | 0.586 | 0.98 |
| legend-of-zelda-the-a-link-to-the-past | 0.489 | 0.489 | 0.492 | 0.98 |
| super-mario-world | 0.387 | 0.387 | 0.399 | 0.95 |
| super-mario-kart | 0.365 | 0.365 | 0.374 | 0.98 |
| super-metroid | 0.367 | 0.367 | 0.367 | 0.95 |
| f-zero | 0.238 | 0.265 | 0.334 | 0.68 |
| chrono-trigger | 0.271 | 0.273 | 0.281 | 0.82 |
| doom | 0.227 | 0.227 | 0.229 | 0.98 |
| clock-tower | 0.187 | 0.187 | 0.180 | 0.61 |
| capcoms-soccer-shootout | 0.095 | 0.149 | 0.140 | 0.56 |
| star-fox | 0.055 | 0.056 | 0.092 | 0.58 |
| mortal-kombat | 0.095 | 0.095 | 0.090 | 0.85 |
| final-fantasy-iv | 0.066 | 0.066 | 0.069 | 0.88 |
| bust-a-move | 0.000 | 0.000 | 0.000 | 0.93 |
| jurassic-park | 0.000 | 0.000 | 0.000 | 0.80 |
