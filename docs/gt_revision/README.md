# Revisão do ground truth (15/11/2026)

O ground truth do dataset foi revisado ouvindo os vídeos, a partir dos trechos que nenhum dos seis identificadores acertava com
as fronteiras do GT. Os arquivos desta pasta listam o que mudou em cada jogo; o dataset (`dataset/`, fora do controle de versão)
guarda o resultado, e o original de cada `ground_truth.json` alterado ficou em backup local.

- `capcoms-soccer-shootout.json`: 31 rótulos (revisão completa do jogo).
- `super-mario-world.json`: 7 rótulos/limites e 1 divisão de trecho (97 → 98 trechos).
- `batch3-nine-games.json`: `tetris-attack`, `donkey-kong-country`, `simcity`, `chrono-trigger`, `final-fantasy-iv`, `legend-of-zelda-the-a-link-to-the-past`,
  `front-mission-gun-hazard`, `star-fox` (rótulos) e `mortal-kombat` (2 divisões, 55 → 57 trechos); `super-mario-kart`, `super-metroid` e `bust-a-move`
  foram revisados sem mudanças.
- `harvest-moon.json`: revisão **incompleta**; o item foi retirado das contas até o GT ser refeito.
- Não revisados: `doom`, `f-zero`, `jurassic-park`, `clock-tower`, `street-fighter-ii`.

**Viés conhecido.** A revisão só olhou trechos que os métodos erravam, e em todos os casos a resposta dos métodos estava certa. Os resultados
sobem por construção e os jogos revisados deixam de ser uma medida independente dos modelos; não houve auditoria dos trechos que os métodos acertam.

Depois de revisar o GT, `mirbench rescore --dataset <dataset>` repontua `runs/` e `results/` sem reclassificar (ver o README).
