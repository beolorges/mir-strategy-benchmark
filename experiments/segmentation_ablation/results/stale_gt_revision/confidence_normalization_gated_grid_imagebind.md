# Normalização da confiança por jogo: gated_grid_imagebind

19 itens. Cada item tem a confiança reescalada com a própria distribuição e depois se descartam os trechos abaixo do limiar. Acerto = `selective_accuracy` por tempo (frames mantidos certos / frames mantidos); perda = fração dos frames do item sem resposta (inclui o que o gate já deixava descoberto). Confiança média = confidence **crua** do que ficou.

## Limiar 0.3 aplicado depois de normalizar

| normalização | acerto (tempo) | perda (tempo) | acerto (itens) | perda (itens) | perda mín–máx entre itens | confiança média | `frame_accuracy` | música coberta |
|---|---|---|---|---|---|---|---|---|
| sem normalizar | 0.183 | 0.060 | 0.183 | 0.061 | 0.002–0.388 | 0.726 | 0.222 | 0.986 |
| min-max por jogo | 0.187 | 0.142 | 0.187 | 0.143 | 0.015–0.410 | 0.742 | 0.216 | 0.900 |
| min-max robusta (p5–p95) | 0.197 | 0.267 | 0.196 | 0.267 | 0.171–0.454 | 0.758 | 0.208 | 0.770 |
| ranking por jogo | 0.201 | 0.342 | 0.202 | 0.343 | 0.302–0.570 | 0.767 | 0.205 | 0.691 |

Cada normalização perde uma fração diferente do tempo para o mesmo limiar, então esta tabela sozinha não diz qual é melhor. A comparação justa está abaixo.

## Acerto à mesma perda total

Para cada perda alvo, o acerto por tempo de cada normalização (interpolado ao longo do limiar) e a diferença contra a confiança crua, com IC 95% por bootstrap sobre os itens (2.000 reamostragens).

| perda | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.10 | 0.178 | 0.184 (+0.006; -0.000 a +0.012) | 0.186 (+0.009; -0.000 a +0.012) | 0.187 (+0.009; -0.000 a +0.014) |
| 0.15 | 0.174 | 0.188 (+0.013; -0.002 a +0.022) | 0.188 (+0.013; -0.002 a +0.024) | 0.188 (+0.013; -0.004 a +0.022) |
| 0.20 | 0.176 | 0.192 (+0.015; -0.002 a +0.031) | 0.193 (+0.017; -0.002 a +0.035) | 0.191 (+0.015; -0.004 a +0.032) |
| 0.30 | 0.177 | 0.201 (+0.024; +0.003 a +0.047) | 0.200 (+0.023; -0.001 a +0.051) | 0.200 (+0.023; -0.001 a +0.052) |
| 0.40 | 0.187 | 0.205 (+0.018; -0.006 a +0.051) | 0.208 (+0.021; -0.008 a +0.061) | 0.208 (+0.021; -0.010 a +0.062) |
| 0.50 | 0.200 | 0.212 (+0.012; -0.013 a +0.044) | 0.218 (+0.018; -0.013 a +0.061) | 0.214 (+0.013; -0.023 a +0.058) |
| 0.60 | 0.215 | 0.229 (+0.013; -0.012 a +0.045) | 0.234 (+0.019; -0.017 a +0.066) | 0.222 (+0.007; -0.033 a +0.059) |

## Quanto descartar para chegar a um acerto-alvo

Perda total (fração do tempo sem resposta) em que o acerto por tempo chega ao alvo, e as horas que sobram (de 9.06 h no total; a perda inclui o tempo que o gate já deixa sem cobertura). `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.994 (0.06 h) | — | — | — |
| 0.85 | 0.994 (0.05 h) | — | — | — |
| 0.90 | 0.994 (0.05 h) | — | — | — |
| 0.95 | 0.998 (0.02 h) | — | — | — |

## Quanto da música anotada fica ao chegar ao acerto-alvo

Fração do tempo de música anotada (somado entre os itens) que continua coberta por um trecho mantido quando o acerto por tempo chega ao alvo. Descartar silêncio ou tempo sem música não reduz esta fração; só o descarte de música a reduz. `—`: o alvo nunca é atingido.

| acerto-alvo | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| 0.80 | 0.007 | — | — | — |
| 0.85 | 0.006 | — | — | — |
| 0.90 | 0.006 | — | — | — |
| 0.95 | 0.002 | — | — | — |

## Perda por item no limiar do cabeçalho

| item | sem normalizar | min-max por jogo | min-max robusta (p5–p95) | ranking por jogo |
|---|---|---|---|---|
| bust-a-move | 0.051 | 0.212 | 0.300 | 0.340 |
| capcoms-soccer-shootout | 0.007 | 0.034 | 0.346 | 0.307 |
| chrono-trigger | 0.194 | 0.234 | 0.319 | 0.409 |
| clock-tower | 0.388 | 0.410 | 0.454 | 0.570 |
| donkey-kong-country | 0.004 | 0.015 | 0.171 | 0.306 |
| doom | 0.010 | 0.110 | 0.177 | 0.310 |
| f-zero | 0.016 | 0.129 | 0.185 | 0.311 |
| final-fantasy-iv | 0.076 | 0.098 | 0.178 | 0.357 |
| front-mission-gun-hazard | 0.048 | 0.112 | 0.213 | 0.335 |
| jurassic-park | 0.054 | 0.159 | 0.202 | 0.319 |
| legend-of-zelda-the-a-link-to-the-past | 0.008 | 0.064 | 0.181 | 0.308 |
| mortal-kombat | 0.106 | 0.235 | 0.312 | 0.381 |
| simcity | 0.003 | 0.064 | 0.228 | 0.306 |
| star-fox | 0.041 | 0.153 | 0.368 | 0.329 |
| street-fighter-ii | 0.035 | 0.086 | 0.222 | 0.335 |
| super-mario-kart | 0.002 | 0.091 | 0.324 | 0.302 |
| super-mario-world | 0.025 | 0.075 | 0.271 | 0.321 |
| super-metroid | 0.032 | 0.159 | 0.297 | 0.324 |
| tetris-attack | 0.057 | 0.275 | 0.332 | 0.344 |

## Acerto por item no limiar 0.3 (do que ficou)

Ordenado pelo acerto com min-max. `sem filtro` = acerto sobre o tempo que o gate cobre; `mantido` = fração dos frames do item que sobrou.

| item | sem filtro | confiança crua | min-max | mantido (min-max) |
|---|---|---|---|---|
| jurassic-park | 0.380 | 0.391 | 0.381 | 0.84 |
| tetris-attack | 0.279 | 0.279 | 0.307 | 0.72 |
| capcoms-soccer-shootout | 0.296 | 0.296 | 0.288 | 0.97 |
| final-fantasy-iv | 0.273 | 0.273 | 0.280 | 0.90 |
| chrono-trigger | 0.290 | 0.283 | 0.253 | 0.77 |
| front-mission-gun-hazard | 0.220 | 0.220 | 0.236 | 0.89 |
| legend-of-zelda-the-a-link-to-the-past | 0.207 | 0.207 | 0.214 | 0.94 |
| simcity | 0.201 | 0.201 | 0.208 | 0.94 |
| street-fighter-ii | 0.188 | 0.188 | 0.199 | 0.91 |
| super-metroid | 0.168 | 0.168 | 0.180 | 0.84 |
| doom | 0.166 | 0.166 | 0.172 | 0.89 |
| donkey-kong-country | 0.161 | 0.161 | 0.162 | 0.98 |
| super-mario-kart | 0.136 | 0.136 | 0.149 | 0.91 |
| clock-tower | 0.139 | 0.140 | 0.145 | 0.59 |
| star-fox | 0.143 | 0.143 | 0.143 | 0.85 |
| mortal-kombat | 0.129 | 0.129 | 0.139 | 0.77 |
| super-mario-world | 0.050 | 0.050 | 0.052 | 0.93 |
| f-zero | 0.045 | 0.045 | 0.038 | 0.87 |
| bust-a-move | 0.000 | 0.000 | 0.000 | 0.79 |
