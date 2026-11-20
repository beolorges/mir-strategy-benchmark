# Normalização da confiança por jogo: self_similarity_chroma

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.597 | 0.605 | 0.586 | 0.604 | 0.258–0.911 | 0.493 | 0.343 | 0.435 |
| min-max por jogo | 0.607 | 0.636 | 0.585 | 0.635 | 0.433–0.904 | 0.501 | 0.329 | 0.399 |
| min-max robusta (p5–p95) | 0.587 | 0.600 | 0.568 | 0.603 | 0.392–0.869 | 0.482 | 0.340 | 0.431 |
| ranking por jogo | 0.499 | 0.383 | 0.490 | 0.384 | 0.309–0.578 | 0.394 | 0.390 | 0.669 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.417 | 0.418 (+0.001; -0.001 a +0.005) | 0.420 (+0.003; -0.000 a +0.008) | 0.418 (+0.001; -0.008 a +0.005) |
| 0.15 | 0.435 | 0.435 (-0.000; -0.004 a +0.007) | 0.437 (+0.002; -0.005 a +0.008) | 0.419 (-0.017; -0.038 a +0.005) |
| 0.20 | 0.452 | 0.454 (+0.002; -0.010 a +0.025) | 0.445 (-0.008; -0.029 a +0.009) | 0.436 (-0.017; -0.048 a +0.007) |
| 0.30 | 0.470 | 0.483 (+0.014; -0.022 a +0.049) | 0.473 (+0.004; -0.028 a +0.023) | 0.464 (-0.005; -0.036 a +0.017) |
| 0.40 | 0.513 | 0.509 (-0.004; -0.030 a +0.029) | 0.525 (+0.012; -0.016 a +0.035) | 0.509 (-0.004; -0.039 a +0.027) |
| 0.50 | 0.538 | 0.556 (+0.018; -0.028 a +0.041) | 0.555 (+0.017; -0.019 a +0.034) | 0.531 (-0.007; -0.063 a +0.033) |
| 0.60 | 0.594 | 0.602 (+0.009; -0.028 a +0.034) | 0.587 (-0.007; -0.040 a +0.029) | 0.558 (-0.035; -0.088 a +0.020) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.999 (0.01 h) | 0.985 (0.14 h) | — | — |
| 0.85 | 0.999 (0.01 h) | — | — | — |
| 0.90 | 0.999 (0.01 h) | — | — | — |
| 0.95 | 0.999 (0.01 h) | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.001 | 0.017 | — | — |
| 0.85 | 0.001 | — | — | — |
| 0.90 | 0.001 | — | — | — |
| 0.95 | 0.001 | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 0.911 | 0.712 | 0.734 | 0.375 |
| capcoms-soccer-shootout | 0.660 | 0.606 | 0.602 | 0.425 |
| chrono-trigger | 0.448 | 0.599 | 0.583 | 0.448 |
| clock-tower | 0.882 | 0.882 | 0.869 | 0.578 |
| donkey-kong-country | 0.528 | 0.547 | 0.547 | 0.354 |
| doom | 0.601 | 0.595 | 0.609 | 0.313 |
| f-zero | 0.448 | 0.448 | 0.444 | 0.348 |
| final-fantasy-iv | 0.478 | 0.592 | 0.592 | 0.362 |
| front-mission-gun-hazard | 0.506 | 0.548 | 0.591 | 0.389 |
| jurassic-park | 0.258 | 0.437 | 0.437 | 0.427 |
| legend-of-zelda-the-a-link-to-the-past | 0.568 | 0.694 | 0.531 | 0.338 |
| mortal-kombat | 0.354 | 0.521 | 0.554 | 0.437 |
| simcity | 0.707 | 0.904 | 0.688 | 0.309 |
| star-fox | 0.894 | 0.894 | 0.743 | 0.402 |
| street-fighter-ii | 0.779 | 0.711 | 0.779 | 0.371 |
| super-mario-kart | 0.765 | 0.517 | 0.430 | 0.329 |
| super-mario-world | 0.807 | 0.847 | 0.751 | 0.383 |
| super-metroid | 0.338 | 0.433 | 0.392 | 0.333 |
| tetris-attack | 0.545 | 0.587 | 0.587 | 0.375 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| f-zero | 0.758 | 0.957 | 0.957 | 0.55 |
| capcoms-soccer-shootout | 0.628 | 0.946 | 0.899 | 0.39 |
| street-fighter-ii | 0.432 | 0.842 | 0.833 | 0.29 |
| simcity | 0.334 | 0.640 | 0.763 | 0.10 |
| jurassic-park | 0.710 | 0.781 | 0.752 | 0.56 |
| doom | 0.786 | 0.681 | 0.686 | 0.41 |
| chrono-trigger | 0.449 | 0.568 | 0.684 | 0.40 |
| legend-of-zelda-the-a-link-to-the-past | 0.323 | 0.566 | 0.635 | 0.31 |
| front-mission-gun-hazard | 0.471 | 0.591 | 0.622 | 0.45 |
| donkey-kong-country | 0.401 | 0.588 | 0.593 | 0.45 |
| bust-a-move | 0.209 | 0.762 | 0.582 | 0.29 |
| tetris-attack | 0.350 | 0.505 | 0.526 | 0.41 |
| super-mario-kart | 0.300 | 0.582 | 0.480 | 0.48 |
| super-mario-world | 0.324 | 0.467 | 0.464 | 0.15 |
| star-fox | 0.285 | 0.455 | 0.455 | 0.11 |
| super-metroid | 0.279 | 0.403 | 0.408 | 0.57 |
| final-fantasy-iv | 0.297 | 0.443 | 0.355 | 0.41 |
| mortal-kombat | 0.190 | 0.222 | 0.291 | 0.48 |
| clock-tower | 0.146 | 0.136 | 0.136 | 0.12 |
