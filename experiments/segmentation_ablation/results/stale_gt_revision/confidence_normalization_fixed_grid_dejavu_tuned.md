# Normalização da confiança por jogo: fixed_grid_dejavu_tuned

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.722 | 0.975 | 0.579 | 0.976 | 0.878–1.000 | 0.374 | 0.142 | 0.037 |
| min-max por jogo | 0.673 | 0.551 | 0.668 | 0.566 | 0.000–0.959 | 0.097 | 0.391 | 0.457 |
| min-max robusta (p5–p95) | 0.694 | 0.445 | 0.705 | 0.450 | 0.000–0.851 | 0.087 | 0.471 | 0.590 |
| ranking por jogo | 0.771 | 0.499 | 0.730 | 0.496 | 0.300–1.000 | 0.107 | 0.477 | 0.553 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.700 | 0.705 (+0.004; -0.028 a +0.011) | 0.680 (-0.021; -0.033 a -0.005) | 0.695 (-0.005; -0.019 a +0.000) |
| 0.15 | 0.722 | 0.716 (-0.006; -0.055 a +0.021) | 0.702 (-0.020; -0.055 a +0.001) | 0.712 (-0.010; -0.042 a +0.001) |
| 0.20 | 0.741 | 0.716 (-0.025; -0.079 a +0.023) | 0.714 (-0.027; -0.082 a +0.009) | 0.717 (-0.025; -0.071 a +0.002) |
| 0.30 | 0.780 | 0.710 (-0.070; -0.130 a +0.013) | 0.704 (-0.076; -0.134 a +0.008) | 0.715 (-0.065; -0.111 a +0.007) |
| 0.40 | 0.775 | 0.707 (-0.068; -0.189 a +0.020) | 0.701 (-0.074; -0.194 a +0.018) | 0.738 (-0.037; -0.117 a +0.022) |
| 0.50 | 0.772 | 0.687 (-0.085; -0.243 a +0.028) | 0.682 (-0.089; -0.249 a +0.028) | 0.771 (-0.001; -0.066 a +0.037) |
| 0.60 | 0.766 | 0.664 (-0.101; -0.302 a +0.040) | 0.658 (-0.108; -0.311 a +0.037) | 0.774 (+0.009; -0.034 a +0.048) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.992 (0.08 h) | — | — | — |
| 0.85 | 0.995 (0.04 h) | — | — | — |
| 0.90 | 0.996 (0.04 h) | — | — | — |
| 0.95 | 0.996 (0.03 h) | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.009 | — | — | — |
| 0.85 | 0.005 | — | — | — |
| 0.90 | 0.005 | — | — | — |
| 0.95 | 0.004 | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 1.000 | 0.189 | 0.189 | 0.983 |
| capcoms-soccer-shootout | 1.000 | 0.289 | 0.450 | 0.450 |
| chrono-trigger | 1.000 | 0.949 | 0.410 | 0.410 |
| clock-tower | 0.961 | 0.884 | 0.851 | 0.784 |
| donkey-kong-country | 1.000 | 0.811 | 0.533 | 0.378 |
| doom | 1.000 | 0.283 | 0.283 | 0.483 |
| f-zero | 0.944 | 0.678 | 0.622 | 0.333 |
| final-fantasy-iv | 1.000 | 0.750 | 0.150 | 0.750 |
| front-mission-gun-hazard | 0.878 | 0.644 | 0.567 | 0.300 |
| jurassic-park | 1.000 | 0.000 | 0.000 | 1.000 |
| legend-of-zelda-the-a-link-to-the-past | 1.000 | 0.344 | 0.344 | 0.344 |
| mortal-kombat | 1.000 | 0.845 | 0.820 | 0.515 |
| simcity | 1.000 | 0.578 | 0.578 | 0.494 |
| star-fox | 1.000 | 0.418 | 0.418 | 0.418 |
| street-fighter-ii | 0.990 | 0.959 | 0.353 | 0.353 |
| super-mario-kart | 0.889 | 0.483 | 0.461 | 0.306 |
| super-mario-world | 0.878 | 0.578 | 0.550 | 0.311 |
| super-metroid | 1.000 | 0.611 | 0.506 | 0.344 |
| tetris-attack | 1.000 | 0.466 | 0.466 | 0.466 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| final-fantasy-iv | 0.776 | — | 0.991 | 0.25 |
| doom | 0.896 | — | 0.955 | 0.72 |
| simcity | 0.954 | — | 0.951 | 0.42 |
| capcoms-soccer-shootout | 0.871 | — | 0.862 | 0.71 |
| front-mission-gun-hazard | 0.834 | 0.800 | 0.831 | 0.36 |
| tetris-attack | 0.634 | — | 0.809 | 0.53 |
| star-fox | 0.743 | — | 0.780 | 0.58 |
| f-zero | 0.876 | 0.080 | 0.779 | 0.32 |
| super-metroid | 0.667 | — | 0.764 | 0.39 |
| legend-of-zelda-the-a-link-to-the-past | 0.704 | — | 0.705 | 0.66 |
| super-mario-world | 0.611 | 0.686 | 0.676 | 0.42 |
| super-mario-kart | 0.587 | 0.950 | 0.565 | 0.52 |
| clock-tower | 0.127 | 0.957 | 0.529 | 0.12 |
| mortal-kombat | 0.535 | — | 0.517 | 0.16 |
| street-fighter-ii | 0.676 | 0.000 | 0.500 | 0.04 |
| chrono-trigger | 0.552 | — | 0.467 | 0.05 |
| donkey-kong-country | 0.677 | — | 0.376 | 0.19 |
| bust-a-move | 0.321 | — | 0.356 | 0.81 |
| jurassic-park | 0.272 | — | 0.272 | 1.00 |
