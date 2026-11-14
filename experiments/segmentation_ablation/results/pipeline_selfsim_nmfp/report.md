# self_similarity (melhor da rodada 2) x nmfp - pipeline ponta a ponta

20 itens, 1004 trechos. Previsão registrada antes: frame ~0,66 (0,62 a 0,69).

| Segmentador | frame_accuracy | acerto por trecho (majority) |
|---|---|---|
| **melhor da rodada 2** | **0.605** | **0.601** |
| fixed_grid | 0.665 | 0.702 |
| self_similarity | 0.656 | 0.723 |
| energy | 0.481 | 0.558 |

## Diferença pareada por item (IC 95% por bootstrap)

- contra fixed_grid, frame_accuracy: -0.060 (IC -0.159 a +0.029)
- contra fixed_grid, majority: -0.101 (IC -0.154 a -0.048)
- contra self_similarity, frame_accuracy: -0.052 (IC -0.118 a +0.008)
- contra self_similarity, majority: -0.122 (IC -0.172 a -0.073)
- contra energy, frame_accuracy: +0.124 (IC +0.054 a +0.194)
- contra energy, majority: +0.043 (IC -0.040 a +0.146)

**Regra pré-declarada (IC contra a fixed_grid, frame_accuracy, exclui zero): sem diferença comprovada**

## Por item (frame_accuracy)

| item | melhor r2 | fixed_grid | self_similarity |
|---|---|---|---|
| bust-a-move | 0.454 | 0.832 | 0.822 |
| capcoms-soccer-shootout | 0.508 | 0.402 | 0.317 |
| chrono-trigger | 0.713 | 0.567 | 0.689 |
| clock-tower | 0.466 | 0.132 | 0.505 |
| donkey-kong-country | 0.658 | 0.682 | 0.591 |
| doom | 0.987 | 0.968 | 0.968 |
| f-zero | 0.719 | 0.929 | 0.913 |
| final-fantasy-iv | 0.706 | 0.686 | 0.718 |
| front-mission-gun-hazard | 0.655 | 0.736 | 0.782 |
| harvest-moon | 0.090 | 0.085 | 0.092 |
| jurassic-park | 0.927 | 0.909 | 0.849 |
| legend-of-zelda-the-a-link-to-the-past | 0.304 | 0.500 | 0.517 |
| mortal-kombat | 0.914 | 0.685 | 0.829 |
| simcity | 0.302 | 0.900 | 0.637 |
| star-fox | 0.575 | 0.689 | 0.644 |
| street-fighter-ii | 0.815 | 0.760 | 0.781 |
| super-mario-kart | 0.419 | 0.805 | 0.641 |
| super-mario-world | 0.446 | 0.644 | 0.365 |
| super-metroid | 0.656 | 0.652 | 0.623 |
| tetris-attack | 0.781 | 0.729 | 0.847 |
