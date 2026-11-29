# Revisão do ground truth (novembro de 2026)

O autor do trabalho revisou manualmente, ouvindo os vídeos, o ground truth de todos os jogos avaliados. Esta pasta não é o registro
completo dessa revisão: os arquivos listam correções comunicadas durante o trabalho, em trechos em que os métodos também haviam
respondido, que eram os cenários em que havia erro a corrigir. O dataset (`dataset/`, fora do controle de versão) guarda o resultado, e o
original de cada `ground_truth.json` alterado ficou em backup local.

- `capcoms-soccer-shootout.json`: 31 rótulos (revisão completa do jogo).
- `super-mario-world.json`: 7 rótulos/limites e 1 divisão de trecho (97 → 98 trechos).
- `batch3-nine-games.json`: `tetris-attack`, `donkey-kong-country`, `simcity`, `chrono-trigger`, `final-fantasy-iv`, `legend-of-zelda-the-a-link-to-the-past`,
  `front-mission-gun-hazard`, `star-fox` (rótulos) e `mortal-kombat` (2 divisões, 55 → 57 trechos); `super-mario-kart`, `super-metroid` e `bust-a-move`
  foram revisados sem mudanças.
- `harvest-moon.json`: revisão **incompleta**; o item foi retirado das contas até o GT ser refeito.
- `selfsim-gaps-2026-11-18.json` (18/11/2026): 9 trechos de música que estavam anotados como silêncio (lacuna do GT), achados onde o
  `self_similarity` e o NMFP (confiança >= 0,5) apontam uma faixa dentro de uma lacuna; o usuário ouviu os clipes e confirmou. Aplicados com
  `scripts/apply_gt_additions.py` (valida que não pisa em música anotada, guarda backup `ground_truth.pre_<tag>.json` e, se o GT tem silêncio, refaz o silêncio):
  `chrono-trigger` 2, `super-metroid` 3, `donkey-kong-country` 2, `clock-tower` 1, `capcoms-soccer-shootout` 1. Mudam as fronteiras do GT, então
  a segmentação desses itens precisa de `bench-segmentation --force-items` e a identificação, de nova rodada.
- `selfsim-disagreements-2026-11-18.json` (18/11/2026): 19 trechos em que o `self_similarity` e o NMFP (confiança >= 0,7) apontam uma faixa
  diferente da anotada; o usuário ouviu os 20 clipes candidatos e confirmou 19 (o Star Fox, 3,5 a 39,2 s, não foi confirmado). Cada trecho
  sobrescreve o que o GT tinha ali (`with_replacements` em `scripts/apply_gt_additions.py` recorta os segmentos cruzados e absorve sobras
  de menos de 1 s): `legend-of-zelda-the-a-link-to-the-past` 8 (`audio_0006` em 5 trechos dentro do antigo `audio_0007`), `super-metroid` 4,
  `super-mario-world` 3, `final-fantasy-iv` 2, `chrono-trigger` 1, `front-mission-gun-hazard` 1. O caso 9 do Zelda teve o fim ajustado de
  987,405 para 987,52 s. Backups `ground_truth.pre_<tag>.json`. Mesma consequência: rerodar a segmentação desses itens e reclassificar.
- `selfsim-disagreements-level2-2026-11-18.json` (18/11/2026): o mesmo levantamento para confiança do NMFP entre 0,5 e 0,7; o usuário ouviu os
  27 clipes e confirmou 21 (não confirmados: `final-fantasy-iv` 119 a 132 s e 178 a 237 s, `legend-of-zelda-the-a-link-to-the-past` 81 a 88 s,
  `simcity` 702 a 733 s e 1558 a 1568 s, `super-metroid` 458 a 468 s; ficam listados no JSON em `not_confirmed`): `super-metroid` 7,
  `super-mario-world` 5, `mortal-kombat` 4, `front-mission-gun-hazard` 2, `legend-of-zelda-the-a-link-to-the-past` 2,
  `capcoms-soccer-shootout` 1. O caso 1 da Capcom é o maior: 237 s (1295 a 1533 s) viram uma `audio_0017` contínua e substituem 6 segmentos
  (entre eles dois de 8 s de `audio_0025`). Neste lote o script passou a juntar vizinhos da mesma faixa encostados no trecho novo (Zelda
  `audio_0006` em 385,8 a 433,5 s e 614,4 a 668,7 s, Super Mario World `12b Athletic (Yoshi)` em 301,7 a 368,4 s, Zelda `audio_0004` em
  244,0 a 301,3 s), e o arquivo do nível 1 foi reaplicado para valer a mesma regra.
- **Silêncio fora do GT (18/11/2026).** Os segmentos `silence.wav` que o GT chegou a ter (17/11/2026) foram removidos de todos os itens
  (`python -m mirbench.silence --remove`): o GT só tem música e o tempo não anotado fica sem classe. A música anotada é a mesma, com as
  revisões acima (774 segmentos em 19 itens).

**Viés.** A anotação e a revisão são manuais. Segundo o autor, que revisou o ground truth de todos os jogos avaliados, não há viés
específico a favor de um identificador ou segmentador: o viés possível é o de uma análise humana manual. A concordância entre anotadores
independentes não foi medida.

Depois de revisar o GT, `mirbench rescore --dataset <dataset>` repontua `runs/` e `results/` sem reclassificar (ver o README).
