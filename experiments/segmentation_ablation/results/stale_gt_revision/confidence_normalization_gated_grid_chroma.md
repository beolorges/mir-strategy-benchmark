# Normalização da confiança por jogo: gated_grid_chroma

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.395 | 0.596 | 0.430 | 0.589 | 0.247–0.994 | 0.475 | 0.259 | 0.447 |
| min-max por jogo | 0.383 | 0.585 | 0.398 | 0.582 | 0.374–0.883 | 0.459 | 0.259 | 0.452 |
| min-max robusta (p5–p95) | 0.358 | 0.543 | 0.355 | 0.539 | 0.401–0.808 | 0.440 | 0.264 | 0.496 |
| ranking por jogo | 0.296 | 0.342 | 0.291 | 0.343 | 0.303–0.572 | 0.384 | 0.275 | 0.708 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.240 | 0.242 (+0.001; -0.001 a +0.004) | 0.243 (+0.002; -0.001 a +0.005) | 0.243 (+0.002; -0.001 a +0.005) |
| 0.15 | 0.250 | 0.252 (+0.002; -0.002 a +0.006) | 0.252 (+0.002; -0.003 a +0.007) | 0.252 (+0.002; -0.004 a +0.007) |
| 0.20 | 0.261 | 0.263 (+0.001; -0.004 a +0.008) | 0.263 (+0.002; -0.006 a +0.009) | 0.262 (+0.001; -0.006 a +0.009) |
| 0.30 | 0.286 | 0.289 (+0.003; -0.008 a +0.015) | 0.285 (-0.001; -0.011 a +0.012) | 0.284 (-0.002; -0.015 a +0.012) |
| 0.40 | 0.313 | 0.315 (+0.001; -0.012 a +0.015) | 0.312 (-0.002; -0.014 a +0.013) | 0.312 (-0.001; -0.017 a +0.015) |
| 0.50 | 0.352 | 0.346 (-0.005; -0.020 a +0.011) | 0.344 (-0.008; -0.026 a +0.010) | 0.343 (-0.009; -0.030 a +0.010) |
| 0.60 | 0.398 | 0.393 (-0.005; -0.026 a +0.010) | 0.386 (-0.011; -0.042 a +0.010) | 0.382 (-0.016; -0.046 a +0.011) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.981 (0.17 h) | 0.992 (0.07 h) | — | — |
| 0.85 | 0.998 (0.02 h) | — | — | — |
| 0.90 | 0.998 (0.01 h) | — | — | — |
| 0.95 | 0.999 (0.01 h) | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.021 | 0.009 | — | — |
| 0.85 | 0.002 | — | — | — |
| 0.90 | 0.002 | — | — | — |
| 0.95 | 0.002 | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 0.994 | 0.462 | 0.479 | 0.336 |
| capcoms-soccer-shootout | 0.872 | 0.883 | 0.598 | 0.309 |
| chrono-trigger | 0.456 | 0.490 | 0.462 | 0.411 |
| clock-tower | 0.808 | 0.808 | 0.808 | 0.572 |
| donkey-kong-country | 0.396 | 0.507 | 0.551 | 0.307 |
| doom | 0.600 | 0.556 | 0.528 | 0.310 |
| f-zero | 0.740 | 0.718 | 0.646 | 0.317 |
| final-fantasy-iv | 0.474 | 0.582 | 0.609 | 0.357 |
| front-mission-gun-hazard | 0.411 | 0.477 | 0.586 | 0.334 |
| jurassic-park | 0.247 | 0.374 | 0.485 | 0.319 |
| legend-of-zelda-the-a-link-to-the-past | 0.599 | 0.434 | 0.468 | 0.311 |
| mortal-kombat | 0.260 | 0.393 | 0.401 | 0.375 |
| simcity | 0.625 | 0.864 | 0.464 | 0.303 |
| star-fox | 0.554 | 0.565 | 0.548 | 0.330 |
| street-fighter-ii | 0.585 | 0.641 | 0.507 | 0.334 |
| super-mario-kart | 0.756 | 0.606 | 0.589 | 0.303 |
| super-mario-world | 0.806 | 0.551 | 0.422 | 0.319 |
| super-metroid | 0.369 | 0.468 | 0.488 | 0.324 |
| tetris-attack | 0.639 | 0.689 | 0.606 | 0.343 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| capcoms-soccer-shootout | 0.180 | 0.778 | 0.833 | 0.12 |
| jurassic-park | 0.548 | 0.618 | 0.673 | 0.63 |
| f-zero | 0.301 | 0.575 | 0.569 | 0.28 |
| street-fighter-ii | 0.260 | 0.460 | 0.517 | 0.36 |
| doom | 0.456 | 0.532 | 0.516 | 0.44 |
| final-fantasy-iv | 0.281 | 0.433 | 0.515 | 0.42 |
| simcity | 0.158 | 0.286 | 0.494 | 0.14 |
| super-metroid | 0.273 | 0.358 | 0.413 | 0.53 |
| star-fox | 0.234 | 0.400 | 0.410 | 0.44 |
| front-mission-gun-hazard | 0.235 | 0.355 | 0.401 | 0.52 |
| donkey-kong-country | 0.268 | 0.385 | 0.390 | 0.49 |
| super-mario-world | 0.174 | 0.436 | 0.333 | 0.45 |
| legend-of-zelda-the-a-link-to-the-past | 0.278 | 0.455 | 0.332 | 0.57 |
| mortal-kombat | 0.190 | 0.230 | 0.274 | 0.61 |
| chrono-trigger | 0.177 | 0.254 | 0.260 | 0.51 |
| tetris-attack | 0.153 | 0.211 | 0.227 | 0.31 |
| super-mario-kart | 0.107 | 0.282 | 0.187 | 0.39 |
| clock-tower | 0.036 | 0.116 | 0.116 | 0.19 |
| bust-a-move | 0.071 | 1.000 | 0.105 | 0.54 |
