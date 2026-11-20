# Normalização da confiança por jogo: fixed_grid_chroma

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.343 | 0.600 | 0.374 | 0.596 | 0.189–0.961 | 0.463 | 0.228 | 0.429 |
| min-max por jogo | 0.342 | 0.597 | 0.376 | 0.594 | 0.108–0.933 | 0.449 | 0.227 | 0.432 |
| min-max robusta (p5–p95) | 0.293 | 0.472 | 0.318 | 0.474 | 0.241–0.764 | 0.404 | 0.224 | 0.553 |
| ranking por jogo | 0.254 | 0.300 | 0.253 | 0.300 | 0.300–0.304 | 0.368 | 0.228 | 0.724 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.217 | 0.218 (+0.001; -0.004 a +0.008) | 0.218 (+0.000; -0.004 a +0.007) | 0.218 (+0.000; -0.005 a +0.007) |
| 0.15 | 0.226 | 0.227 (+0.002; -0.004 a +0.010) | 0.227 (+0.001; -0.004 a +0.008) | 0.227 (+0.001; -0.007 a +0.010) |
| 0.20 | 0.236 | 0.238 (+0.002; -0.005 a +0.012) | 0.234 (-0.001; -0.010 a +0.009) | 0.235 (-0.001; -0.011 a +0.010) |
| 0.30 | 0.259 | 0.260 (+0.001; -0.008 a +0.013) | 0.253 (-0.005; -0.017 a +0.004) | 0.254 (-0.005; -0.020 a +0.008) |
| 0.40 | 0.281 | 0.284 (+0.002; -0.012 a +0.013) | 0.273 (-0.008; -0.024 a +0.008) | 0.273 (-0.008; -0.023 a +0.005) |
| 0.50 | 0.306 | 0.306 (-0.000; -0.016 a +0.016) | 0.301 (-0.005; -0.027 a +0.014) | 0.302 (-0.004; -0.022 a +0.012) |
| 0.60 | 0.343 | 0.343 (-0.001; -0.019 a +0.019) | 0.334 (-0.009; -0.040 a +0.018) | 0.337 (-0.006; -0.030 a +0.018) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.999 (0.01 h) | 0.972 (0.26 h) | — | 0.991 (0.08 h) |
| 0.85 | 0.999 (0.01 h) | — | — | — |
| 0.90 | 0.999 (0.01 h) | — | — | — |
| 0.95 | 0.999 (0.01 h) | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.001 | 0.032 | — | 0.010 |
| 0.85 | 0.001 | — | — | — |
| 0.90 | 0.001 | — | — | — |
| 0.95 | 0.001 | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 0.961 | 0.494 | 0.317 | 0.300 |
| capcoms-soccer-shootout | 0.828 | 0.844 | 0.567 | 0.300 |
| chrono-trigger | 0.454 | 0.108 | 0.346 | 0.300 |
| clock-tower | 0.800 | 0.772 | 0.356 | 0.300 |
| donkey-kong-country | 0.428 | 0.483 | 0.589 | 0.300 |
| doom | 0.639 | 0.533 | 0.533 | 0.300 |
| f-zero | 0.633 | 0.550 | 0.444 | 0.300 |
| final-fantasy-iv | 0.483 | 0.617 | 0.617 | 0.300 |
| front-mission-gun-hazard | 0.406 | 0.528 | 0.661 | 0.300 |
| jurassic-park | 0.267 | 0.411 | 0.422 | 0.300 |
| legend-of-zelda-the-a-link-to-the-past | 0.650 | 0.583 | 0.283 | 0.300 |
| mortal-kombat | 0.189 | 0.241 | 0.241 | 0.301 |
| simcity | 0.611 | 0.933 | 0.306 | 0.300 |
| star-fox | 0.620 | 0.709 | 0.474 | 0.301 |
| street-fighter-ii | 0.733 | 0.743 | 0.764 | 0.302 |
| super-mario-kart | 0.789 | 0.694 | 0.617 | 0.300 |
| super-mario-world | 0.783 | 0.878 | 0.472 | 0.300 |
| super-metroid | 0.383 | 0.544 | 0.456 | 0.300 |
| tetris-attack | 0.660 | 0.614 | 0.551 | 0.304 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| capcoms-soccer-shootout | 0.213 | 0.839 | 0.839 | 0.16 |
| jurassic-park | 0.507 | 0.558 | 0.609 | 0.59 |
| street-fighter-ii | 0.230 | 0.554 | 0.576 | 0.26 |
| doom | 0.445 | 0.572 | 0.554 | 0.47 |
| super-mario-world | 0.153 | 0.449 | 0.500 | 0.12 |
| simcity | 0.112 | 0.231 | 0.458 | 0.07 |
| donkey-kong-country | 0.280 | 0.422 | 0.443 | 0.52 |
| final-fantasy-iv | 0.202 | 0.348 | 0.423 | 0.38 |
| super-metroid | 0.234 | 0.336 | 0.407 | 0.46 |
| f-zero | 0.255 | 0.452 | 0.368 | 0.45 |
| front-mission-gun-hazard | 0.196 | 0.287 | 0.361 | 0.47 |
| legend-of-zelda-the-a-link-to-the-past | 0.230 | 0.317 | 0.307 | 0.42 |
| star-fox | 0.164 | 0.244 | 0.300 | 0.29 |
| bust-a-move | 0.146 | 0.771 | 0.267 | 0.51 |
| tetris-attack | 0.147 | 0.242 | 0.257 | 0.39 |
| super-mario-kart | 0.079 | 0.166 | 0.165 | 0.31 |
| mortal-kombat | 0.119 | 0.145 | 0.152 | 0.76 |
| chrono-trigger | 0.088 | 0.110 | 0.091 | 0.89 |
| clock-tower | 0.014 | 0.072 | 0.063 | 0.23 |
