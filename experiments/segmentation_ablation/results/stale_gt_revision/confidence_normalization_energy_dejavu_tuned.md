# Normalização da confiança por jogo: energy_dejavu_tuned

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.510 | 0.537 | 0.525 | 0.552 | 0.003–1.000 | 0.472 | 0.340 | 0.478 |
| min-max por jogo | 0.519 | 0.202 | 0.545 | 0.214 | 0.003–0.867 | 0.329 | 0.497 | 0.847 |
| min-max robusta (p5–p95) | 0.518 | 0.204 | 0.540 | 0.214 | 0.003–0.858 | 0.330 | 0.496 | 0.846 |
| ranking por jogo | 0.491 | 0.486 | 0.504 | 0.482 | 0.302–1.000 | 0.308 | 0.348 | 0.578 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.507 | 0.508 (+0.001; -0.004 a +0.010) | 0.508 (+0.001; -0.005 a +0.009) | 0.499 (-0.008; -0.015 a +0.008) |
| 0.15 | 0.519 | 0.519 (+0.001; -0.008 a +0.019) | 0.517 (-0.002; -0.009 a +0.018) | 0.504 (-0.014; -0.031 a +0.020) |
| 0.20 | 0.511 | 0.520 (+0.009; -0.014 a +0.028) | 0.519 (+0.008; -0.016 a +0.025) | 0.499 (-0.012; -0.041 a +0.037) |
| 0.30 | 0.492 | 0.513 (+0.021; -0.017 a +0.053) | 0.509 (+0.017; -0.019 a +0.046) | 0.517 (+0.025; -0.035 a +0.065) |
| 0.40 | 0.486 | 0.513 (+0.026; -0.031 a +0.074) | 0.519 (+0.033; -0.031 a +0.067) | 0.503 (+0.016; -0.050 a +0.074) |
| 0.50 | 0.491 | 0.511 (+0.021; -0.072 a +0.089) | 0.500 (+0.009; -0.066 a +0.079) | 0.498 (+0.008; -0.077 a +0.088) |
| 0.60 | 0.515 | 0.464 (-0.051; -0.119 a +0.090) | 0.481 (-0.034; -0.112 a +0.089) | 0.480 (-0.035; -0.115 a +0.127) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.991 (0.08 h) | — | — | 0.983 (0.15 h) |
| 0.85 | 0.992 (0.07 h) | — | — | 0.994 (0.05 h) |
| 0.90 | 0.994 (0.06 h) | — | — | 0.995 (0.05 h) |
| 0.95 | 0.995 (0.05 h) | — | — | 0.995 (0.04 h) |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.010 | — | — | 0.019 |
| 0.85 | 0.009 | — | — | 0.006 |
| 0.90 | 0.007 | — | — | 0.006 |
| 0.95 | 0.006 | — | — | 0.005 |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 1.000 | 0.326 | 0.326 | 0.464 |
| capcoms-soccer-shootout | 0.278 | 0.032 | 0.032 | 1.000 |
| chrono-trigger | 1.000 | 0.264 | 0.264 | 0.483 |
| clock-tower | 0.924 | 0.867 | 0.858 | 0.729 |
| donkey-kong-country | 0.538 | 0.139 | 0.139 | 0.313 |
| doom | 0.027 | 0.027 | 0.027 | 0.353 |
| f-zero | 0.103 | 0.103 | 0.108 | 0.483 |
| final-fantasy-iv | 1.000 | 0.164 | 0.164 | 0.589 |
| front-mission-gun-hazard | 0.154 | 0.106 | 0.095 | 0.491 |
| jurassic-park | 1.000 | 0.332 | 0.332 | 0.332 |
| legend-of-zelda-the-a-link-to-the-past | 0.222 | 0.138 | 0.138 | 0.426 |
| mortal-kombat | 1.000 | 0.796 | 0.767 | 0.471 |
| simcity | 0.003 | 0.003 | 0.003 | 1.000 |
| star-fox | 0.729 | 0.056 | 0.067 | 0.329 |
| street-fighter-ii | 0.774 | 0.220 | 0.159 | 0.336 |
| super-mario-kart | 0.007 | 0.007 | 0.007 | 0.302 |
| super-mario-world | 0.090 | 0.037 | 0.037 | 0.335 |
| super-metroid | 0.644 | 0.377 | 0.377 | 0.346 |
| tetris-attack | 1.000 | 0.064 | 0.158 | 0.371 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| doom | 0.990 | 0.993 | 0.993 | 0.97 |
| mortal-kombat | 0.653 | — | 0.827 | 0.20 |
| front-mission-gun-hazard | 0.772 | 0.792 | 0.800 | 0.89 |
| chrono-trigger | 0.729 | — | 0.779 | 0.74 |
| clock-tower | 0.195 | 0.890 | 0.741 | 0.13 |
| tetris-attack | 0.673 | — | 0.678 | 0.94 |
| f-zero | 0.574 | 0.626 | 0.626 | 0.90 |
| jurassic-park | 0.527 | — | 0.616 | 0.67 |
| bust-a-move | 0.506 | — | 0.554 | 0.67 |
| simcity | 0.512 | 0.512 | 0.512 | 1.00 |
| final-fantasy-iv | 0.479 | — | 0.495 | 0.84 |
| super-metroid | 0.380 | 0.543 | 0.442 | 0.62 |
| legend-of-zelda-the-a-link-to-the-past | 0.482 | 0.422 | 0.423 | 0.86 |
| street-fighter-ii | 0.481 | 0.595 | 0.422 | 0.78 |
| donkey-kong-country | 0.364 | 0.314 | 0.362 | 0.86 |
| capcoms-soccer-shootout | 0.334 | 0.446 | 0.343 | 0.97 |
| star-fox | 0.314 | 0.293 | 0.310 | 0.94 |
| super-mario-world | 0.287 | 0.250 | 0.287 | 0.96 |
| super-mario-kart | 0.148 | 0.147 | 0.147 | 0.99 |
