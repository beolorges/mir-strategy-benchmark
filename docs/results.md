# Resultados

Benchmark nos **19 itens** validados do dataset (`results/bench_*.json`): áudio a 44,1 kHz e primeiros 30 min de cada vídeo, com o ground truth (GT) revisado à mão. As tabelas entre marcadores HTML são geradas por código a partir de `results/`, `runs/` e `experiments/segmentation_ablation/results/` (ver [reproduce.md](reproduce.md)); **não edite os números dessas tabelas**. Em todas as diferenças pareadas o IC 95% vem de bootstrap sobre os itens.

O GT só tem **música**. O tempo sem música anotada (silêncio de verdade, efeito, diálogo ou música que ninguém anotou) não tem classe: nas medidas por tempo ele conta como "sem música" e só acerta quando nenhum trecho previsto o cobre. Nenhum identificador responde "sem música".

O texto segue três perguntas, nesta ordem: quanto a **segmentação** já limita o resultado (seção 1), quanto o **classificador** acerta quando a segmentação é perfeita (seção 2) e quanto sobra no **pipeline** completo, medido segundo a segundo (seção 3).

## 1. Segmentação

### Qualidade das fronteiras (F1)

Boundary F-measure (`mir_eval.segment.detection`) com tolerâncias de 0,5 s e 3 s. Depende só das fronteiras do GT, não dos rótulos.

<!-- mirbench:results:segmentation -->
| Método | P@0.5s | R@0.5s | F1@0.5s | P@3s | R@3s | F1@3s |
|---|---|---|---|---|---|---|
| `energy` | 0.463 | 0.319 | 0.335 | 0.690 | 0.464 | 0.488 |
| `self_similarity` | 0.272 | 0.420 | 0.287 | 0.411 | 0.605 | 0.426 |
| `gated_grid` | 0.111 | 0.361 | 0.157 | 0.229 | 0.683 | 0.319 |
| `fixed_grid` | 0.042 | 0.104 | 0.056 | 0.185 | 0.472 | 0.247 |
<!-- /mirbench:results:segmentation -->

Pelo F1@3 s o `energy` lidera, seguido do `self_similarity`, da `gated_grid` e da `fixed_grid` (grade cega que corta a cada 10 s sem olhar o conteúdo). As diferenças pareadas estão na [seção 4](#4-comparações-pareadas) e a origem de cada número na [seção 5](#5-como-cada-número-é-calculado).

### O teto `A*` e onde a segmentação perde

O F1 mede fronteiras, mas o que importa ao pipeline é o que cada trecho previsto permite acertar. O **teto** `A*` mede isso: é a `frame_accuracy` (grade de 1 s) de um oráculo que dá a cada trecho previsto o rótulo de GT que mais tempo ocupa dentro dele. É o que um classificador perfeito alcançaria com aquela segmentação, e `1 − A*` é a perda que a segmentação introduz. As três últimas colunas decompõem essa perda, em fração da duração do item:

- **música não coberta**: música do GT que não está em nenhum trecho previsto; nenhum identificador a recupera.
- **mistura silêncio-música**: tempo dentro de trechos que mistura música com tempo sem música anotada; o rótulo único do trecho erra uma das partes.
- **mistura de faixas**: música que está em um trecho mas não na faixa majoritária dele; é o erro inevitável de dar um só rótulo a um trecho que cobre mais de uma faixa.

<!-- mirbench:paper:ceiling -->
**Teto `A*` com classificador perfeito** (`frame_accuracy` de um oráculo que dá a cada trecho previsto o rótulo de GT majoritário, música ou silêncio (tempo sem música anotada); média dos itens, IC 95% por bootstrap; as três últimas colunas decompõem `1 − A*`, em fração da duração do item)

| Segmentador | A* | música não coberta | mistura silêncio-música | mistura de faixas |
|---|---|---|---|---|
| `fixed_grid` | 0.909 (0.886-0.930) | 0.000 | 0.052 | 0.039 |
| `gated_grid` | 0.933 (0.911-0.953) | 0.007 | 0.030 | 0.031 |
| `energy` | 0.717 (0.618-0.808) | 0.007 | 0.039 | 0.236 |
| `self_similarity` | 0.871 (0.831-0.907) | 0.030 | 0.031 | 0.068 |
<!-- /mirbench:paper:ceiling -->

- **`gated_grid` tem o maior teto** (0,933; perda 0,067): grade de 10 s só dentro das regiões de música, o gate quase elimina a música não coberta (0,007) e reduz a mistura com silêncio (0,030) em relação à `fixed_grid` (0,052).
- **`fixed_grid`** (0,909): não perde música (cobre tudo), mas rotula tudo, então a perda vem da mistura com tempo sem música (0,052) e de faixas (0,039).
- **`self_similarity`** (0,871): é a única que perde música de forma relevante (0,030) e mistura mais faixas (0,068) que as grades.
- **`energy`** (0,717): produz trechos longos (19,8 por item contra 40,7 do GT e 162,9 da `gated_grid`; `ceiling_table.md`), então quase toda a perda é mistura de faixas (0,236).
- **O F1 não prediz o teto**: a grade cega tem o pior F1 e um teto acima do `self_similarity`; o `energy` tem o melhor F1 e o pior teto.

## 2. Identificação com segmentação perfeita

Cada identificador roda sobre as fronteiras do GT, o que isola o erro de classificação do erro de fronteira. `segment_accuracy` é a fração de trechos (por contagem) com o rótulo certo.

<!-- mirbench:results:identification -->
| Método | segment_accuracy |
|---|---|
| `nmfp` | 0.930 |
| `dejavu_tuned` | 0.804 |
| `dejavu` | 0.787 |
| `chroma` | 0.686 |
| `encodec` | 0.493 |
| `imagebind` | 0.362 |
<!-- /mirbench:results:identification -->

A mesma situação medida por **tempo**, que pesa mais os trechos longos e é a medida compatível com a do pipeline:

<!-- mirbench:paper:identification-time -->
**Identificação com segmentação perfeita, medida por tempo** (acerto ponderado: tempo de música anotada rotulado certo ÷ tempo de música anotada; `frame_accuracy`: grade de 1 s contra o GT inteiro, onde o tempo sem música anotada conta como silêncio e só acerta se nenhum trecho o cobre; médias dos itens)

| Identificador | acerto ponderado | `frame_accuracy` |
|---|---|---|
| `nmfp` | 0.893 | 0.903 |
| `dejavu_tuned` | 0.812 | 0.833 |
| `dejavu` | 0.842 | 0.861 |
| `chroma` | 0.727 | 0.762 |
| `encodec` | 0.487 | 0.527 |
| `imagebind` | 0.293 | 0.365 |
<!-- /mirbench:paper:identification-time -->

O fingerprint neural (`nmfp`) lidera em todas as medidas, seguido do fingerprinting exato (Dejavu) e do croma. Entre `dejavu` e `dejavu_tuned` a diferença é pequena e troca de sinal conforme a medida (por contagem o ajustado vence, +0,017 com IC de −0,026 a +0,051; por tempo vence o base). `encodec` e `imagebind` ficam bem atrás: reduzem cada candidato a um único vetor, por uma janela curta (60 s e três clipes de 2 s), e descartam parte da referência quando ela é mais longa que isso, o que é a norma no dataset (mediana de 71 s por faixa). A procedência do `nmfp` está em [methods-and-metrics.md](methods-and-metrics.md).

### Acerto por jogo

O heatmap mostra onde cada identificador erra:

<!-- mirbench:paper:heatmap -->
**Acerto por jogo com a segmentação perfeita** (`segment_accuracy` de cada identificador nas fronteiras do GT, só música; jogos em ordem decrescente da média)

| Jogo | `nmfp` | `dejavu_tuned` | `dejavu` | `chroma` | `encodec` | `imagebind` |
|---|---|---|---|---|---|---|
| Donkey Kong Country | 0.980 | 0.960 | 0.940 | 0.960 | 0.900 | 0.300 |
| Front Mission: Gun Hazard | 1.000 | 0.969 | 0.969 | 0.844 | 0.750 | 0.438 |
| Street Fighter II | 0.976 | 1.000 | 0.927 | 0.976 | 0.854 | 0.171 |
| Doom | 1.000 | 1.000 | 1.000 | 0.778 | 0.222 | 0.889 |
| Tetris Attack | 1.000 | 0.891 | 0.761 | 0.739 | 0.957 | 0.370 |
| Capcom's Soccer Shootout | 1.000 | 0.960 | 0.946 | 0.689 | 0.405 | 0.608 |
| Clock Tower | 1.000 | 0.800 | 0.800 | 0.600 | 1.000 | 0.400 |
| SimCity | 0.905 | 0.952 | 0.905 | 0.809 | 0.476 | 0.476 |
| F-Zero | 0.964 | 0.750 | 0.714 | 0.893 | 0.679 | 0.357 |
| Zelda: A Link to the Past | 0.879 | 0.758 | 0.788 | 0.727 | 0.727 | 0.424 |
| Super Mario Kart | 0.908 | 0.842 | 0.789 | 0.605 | 0.513 | 0.303 |
| Super Metroid | 0.825 | 0.700 | 0.750 | 0.650 | 0.575 | 0.425 |
| Chrono Trigger | 0.966 | 0.828 | 0.793 | 0.517 | 0.448 | 0.310 |
| Final Fantasy IV | 0.935 | 0.870 | 0.826 | 0.630 | 0.022 | 0.348 |
| Star Fox | 0.897 | 0.793 | 0.793 | 0.621 | 0.207 | 0.310 |
| Mortal Kombat | 1.000 | 0.770 | 0.656 | 0.590 | 0.033 | 0.246 |
| Super Mario World | 0.758 | 0.657 | 0.636 | 0.414 | 0.596 | 0.172 |
| Jurassic Park | 1.000 | 0.333 | 0.222 | 0.889 | 0.000 | 0.333 |
| Bust-A-Move | 0.683 | 0.439 | 0.732 | 0.098 | 0.000 | 0.000 |
| **média** | 0.930 | 0.804 | 0.787 | 0.686 | 0.493 | 0.362 |
<!-- /mirbench:paper:heatmap -->

- O `nmfp` acerta todos os trechos em 7 dos 19 jogos e fica abaixo de 0,90 em cinco (Zelda, Super Metroid, Star Fox, Super Mario World e Bust-A-Move, o pior, com 0,683).
- Os identificadores não falham nos mesmos jogos. `dejavu` e `dejavu_tuned` colapsam no Jurassic Park (0,222 e 0,333) onde o `nmfp` e o `chroma` vão bem (1,000 e 0,889); o `dejavu` é o melhor no Bust-A-Move (0,732 contra 0,683 do `nmfp`); o `imagebind` só se destaca no Doom (0,889).
- O `encodec` varia de 1,000 (Clock Tower) a 0,000 (Jurassic Park e Bust-A-Move), o que confirma que o resultado dele depende muito de como cada faixa é representada por um único vetor.

## 3. Pipeline completo

O identificador roda sobre as fronteiras que o **segmentador** produziu, então as duas etapas contribuem para o erro. A métrica é a `frame_accuracy` (grade de 1 s, o ponto central de cada segundo contra o GT), que também pune música não coberta e rótulo dado a tempo sem música. A tabela traz, ao lado de cada segmentador, o teto `A*` dele, e na última linha cada identificador com segmentação perfeita:

<!-- mirbench:paper:pipeline-matrix -->
**Pipeline completo** (`frame_accuracy`, grade de 1 s contra o GT; `A*` é o teto do segmentador com classificador perfeito; a última linha dá cada identificador com segmentação perfeita; `—` = par não rodado)

| Segmentador | A* | `nmfp` | `dejavu_tuned` | `dejavu` | `chroma` | `encodec` | `imagebind` |
|---|---|---|---|---|---|---|---|
| `gated_grid` | 0.933 | 0.811 | 0.701 | 0.680 | 0.274 | 0.360 | 0.225 |
| `fixed_grid` | 0.909 | 0.754 | 0.654 | 0.635 | 0.202 | 0.310 | 0.174 |
| `self_similarity` | 0.871 | 0.746 | 0.654 | 0.650 | 0.444 | 0.378 | 0.258 |
| `energy` | 0.717 | 0.519 | 0.524 | 0.530 | 0.428 | 0.274 | 0.189 |
| **fronteiras anotadas** | 1.000 | 0.903 | 0.833 | 0.861 | 0.762 | 0.527 | 0.365 |
<!-- /mirbench:paper:pipeline-matrix -->

O pipeline com o `gated_grid` e cada identificador, por jogo:

<!-- mirbench:paper:heatmap-pipeline -->
**Pipeline `gated_grid` + cada identificador, por jogo** (`frame_accuracy`, grade de 1 s contra o GT inteiro; `A*` é o teto do segmentador no jogo com classificador perfeito; jogos na mesma ordem do heatmap anterior)

| Jogo | A* | `nmfp` | `dejavu_tuned` | `dejavu` | `chroma` | `encodec` | `imagebind` |
|---|---|---|---|---|---|---|---|
| Donkey Kong Country | 0.876 | 0.704 | 0.728 | 0.697 | 0.278 | 0.611 | 0.164 |
| Front Mission: Gun Hazard | 0.986 | 0.831 | 0.887 | 0.898 | 0.276 | 0.619 | 0.262 |
| Street Fighter II | 0.851 | 0.774 | 0.720 | 0.695 | 0.276 | 0.602 | 0.207 |
| Doom | 0.996 | 0.979 | 0.941 | 0.887 | 0.461 | 0.234 | 0.173 |
| Tetris Attack | 0.917 | 0.846 | 0.618 | 0.588 | 0.199 | 0.782 | 0.318 |
| Capcom's Soccer Shootout | 0.903 | 0.809 | 0.769 | 0.759 | 0.179 | 0.082 | 0.280 |
| Clock Tower | 0.974 | 0.516 | 0.496 | 0.496 | 0.397 | 0.490 | 0.461 |
| SimCity | 0.974 | 0.908 | 0.953 | 0.953 | 0.159 | 0.583 | 0.202 |
| F-Zero | 0.957 | 0.923 | 0.852 | 0.852 | 0.297 | 0.236 | 0.045 |
| Zelda: A Link to the Past | 0.954 | 0.801 | 0.778 | 0.732 | 0.246 | 0.556 | 0.218 |
| Super Mario Kart | 0.844 | 0.809 | 0.624 | 0.683 | 0.109 | 0.367 | 0.138 |
| Super Metroid | 0.934 | 0.790 | 0.749 | 0.729 | 0.311 | 0.421 | 0.231 |
| Chrono Trigger | 0.957 | 0.777 | 0.703 | 0.710 | 0.301 | 0.382 | 0.382 |
| Final Fantasy IV | 0.927 | 0.815 | 0.843 | 0.839 | 0.325 | 0.126 | 0.321 |
| Star Fox | 0.928 | 0.707 | 0.719 | 0.716 | 0.245 | 0.074 | 0.158 |
| Mortal Kombat | 0.907 | 0.861 | 0.683 | 0.635 | 0.275 | 0.187 | 0.214 |
| Super Mario World | 0.862 | 0.696 | 0.652 | 0.596 | 0.189 | 0.415 | 0.047 |
| Jurassic Park | 0.989 | 0.937 | 0.289 | 0.131 | 0.559 | 0.025 | 0.395 |
| Bust-A-Move | 0.984 | 0.917 | 0.320 | 0.317 | 0.119 | 0.051 | 0.051 |
| **média** | 0.933 | 0.811 | 0.701 | 0.680 | 0.274 | 0.360 | 0.225 |
<!-- /mirbench:paper:heatmap-pipeline -->

- O `nmfp` é o melhor identificador em 14 dos 19 jogos; o `dejavu_tuned` em quatro (Donkey Kong Country, Final Fantasy IV, SimCity e Star Fox) e o `dejavu` em um (Front Mission).
- A distância entre identificadores depende do jogo: em Jurassic Park e Bust-A-Move o `nmfp` faz 0,937 e 0,917 e o Dejavu fica entre 0,131 e 0,320. O Clock Tower é o jogo mais difícil para todos (0,397 a 0,516).
- A coluna `A*` mostra que o segmentador não explica essas diferenças: o teto do `gated_grid` fica entre 0,844 (Super Mario Kart) e 0,996 (Doom) e passa de 0,97 em seis jogos. No Clock Tower o teto é 0,974 e o melhor identificador chega a 0,516, então quase toda a perda vem da identificação; no Doom o `nmfp` fica a 0,017 do teto.

Lista completa dos pares rodados, em ordem decrescente:

<!-- mirbench:results:pipeline -->
| Segmentador | Identificador | frame_accuracy |
|---|---|---|
| `gated_grid` | `nmfp` | 0.811 |
| `fixed_grid` | `nmfp` | 0.754 |
| `self_similarity` | `nmfp` | 0.746 |
| `gated_grid` | `dejavu_tuned` | 0.701 |
| `gated_grid` | `dejavu` | 0.680 |
| `fixed_grid` | `dejavu_tuned` | 0.654 |
| `self_similarity` | `dejavu_tuned` | 0.654 |
| `self_similarity` | `dejavu` | 0.650 |
| `fixed_grid` | `dejavu` | 0.635 |
| `energy` | `dejavu` | 0.530 |
| `energy` | `dejavu_tuned` | 0.524 |
| `energy` | `nmfp` | 0.519 |
| `self_similarity` | `chroma` | 0.444 |
| `energy` | `chroma` | 0.428 |
| `self_similarity` | `encodec` | 0.378 |
| `gated_grid` | `encodec` | 0.360 |
| `fixed_grid` | `encodec` | 0.310 |
| `energy` | `encodec` | 0.274 |
| `gated_grid` | `chroma` | 0.274 |
| `self_similarity` | `imagebind` | 0.258 |
| `gated_grid` | `imagebind` | 0.225 |
| `fixed_grid` | `chroma` | 0.202 |
| `energy` | `imagebind` | 0.189 |
| `fixed_grid` | `imagebind` | 0.174 |
<!-- /mirbench:results:pipeline -->

- **Quanto o pipeline perde para cada etapa.** Com `gated_grid` × `nmfp` (0,811) a segmentação custa 0,067 (`1 − A*`) e o `nmfp` com fronteiras perfeitas custa 0,097 (`1 − 0,903`); somados dão 0,164 e a diferença para a perda total (0,189) é a interação das duas etapas. A razão pipeline/teto (`ceiling_table.md`) é 0,869 na `gated_grid`, 0,857 na `self_similarity`, 0,830 na `fixed_grid` e 0,724 no `energy`.
- **O melhor pipeline é `gated_grid` × `nmfp`**, 0,092 abaixo do `nmfp` com segmentação perfeita.
- **O segmentador pesa tanto quanto o identificador.** Com o `nmfp`, `energy` faz 0,519 e `gated_grid` 0,811; trocar o `nmfp` pelo `dejavu_tuned` sobre a `gated_grid` custa 0,109 (IC de +0,033 a +0,202).
- **A identificação fraca desaba em janelas curtas.** O `chroma` faz 0,202 na grade de 10 s e 0,444 no `self_similarity`, de trechos mais longos (69,8 por item contra 171,9); o `energy`, de trechos ainda mais longos, faz 0,428. A ordem dos segmentadores com o `chroma` segue a duração dos trechos, o que é coerente com a correlação cromática precisar de janelas longas (não foi testado isolando a duração).
- **`gated_grid` (grade só dentro das regiões de música).** +0,057 sobre a `fixed_grid` com o `nmfp` (IC de +0,024 a +0,102; melhor em 15 dos 19 itens). O ganho vem de não rotular o tempo sem música.
- **`self_similarity` e `fixed_grid` são equivalentes no pipeline** (−0,008 com o `nmfp`, IC de −0,073 a +0,059; +0,000 com o `dejavu_tuned`), embora o F1 da primeira seja bem maior. Ambas superam o `energy` com o `nmfp` (+0,227 e +0,235, todos os ICs acima de zero).
- **`energy` com o `dejavu_tuned`** empata com o `nmfp` (−0,005, IC de −0,080 a +0,065): com trechos longos e misturados o identificador deixa de ser o gargalo.
- **Matriz completa (4 segmentadores × 6 identificadores).** Os de embedding ficam baixos com qualquer segmentador (`encodec` entre 0,274 e 0,378, `imagebind` entre 0,174 e 0,258), e as duas configurações do Dejavu ficam a até 0,022 uma da outra em todos os segmentadores. No `energy` os três fingerprints terminam juntos (`dejavu` 0,530, `dejavu_tuned` 0,524, `nmfp` 0,519).
- O `music_events` ainda não foi medido no pipeline.

## 4. Comparações pareadas

Cada linha é a diferença `A − B` na mesma métrica, calculada item a item nos itens que os dois métodos têm em comum (19, salvo indicação). Os valores por item vêm de `results/bench_*.json` e de `ceiling_table.json`, e a tabela é gerada por `experiments/segmentation_ablation/paired_comparisons.py` (via `paper_tables`). O IC 95% é por bootstrap sobre os itens (10.000 reamostragens, semente 0, `evaluate.paired_bootstrap_ci`). "A favor / contra" conta os itens em que A é melhor / pior que B; empates não entram.

<!-- mirbench:paper:paired -->
| Medida | Contexto | Comparação (A − B) | Diferença | IC 95% | a favor / contra |
|---|---|---|---|---|---|
| F1@3 s | — | `energy` − `fixed_grid` | +0,241 | +0,107 a +0,376 | 14 / 5 |
| F1@3 s | — | `self_similarity` − `fixed_grid` | +0,179 | +0,127 a +0,231 | 19 / 0 |
| F1@3 s | — | `energy` − `self_similarity` | +0,062 | −0,035 a +0,163 | 9 / 10 |
| F1@3 s | — | `gated_grid` − `fixed_grid` | +0,072 | +0,040 a +0,107 | 17 / 2 |
| A* | — | `gated_grid` − `fixed_grid` | +0,024 | +0,015 a +0,035 | 18 / 1 |
| A* | — | `gated_grid` − `self_similarity` | +0,062 | +0,039 a +0,089 | 19 / 0 |
| A* | — | `fixed_grid` − `self_similarity` | +0,038 | +0,009 a +0,070 | 11 / 8 |
| A* | — | `fixed_grid` − `energy` | +0,191 | +0,109 a +0,282 | 15 / 4 |
| A* | — | `self_similarity` − `energy` | +0,154 | +0,084 a +0,230 | 16 / 3 |
| segment_accuracy | — | `nmfp` − `dejavu_tuned` | +0,126 | +0,067 a +0,203 | 16 / 2 |
| segment_accuracy | — | `nmfp` − `dejavu` | +0,144 | +0,075 a +0,234 | 16 / 1 |
| segment_accuracy | — | `dejavu_tuned` − `dejavu` | +0,017 | −0,026 a +0,051 | 12 / 3 |
| segment_accuracy | — | `dejavu_tuned` − `chroma` | +0,118 | +0,018 a +0,195 | 16 / 2 |
| segment_accuracy | — | `dejavu` − `chroma` | +0,101 | −0,016 a +0,204 | 15 / 4 |
| segment_accuracy | — | `chroma` − `encodec` | +0,193 | +0,058 a +0,336 | 15 / 3 |
| frame_accuracy | com `nmfp` | `gated_grid` − `fixed_grid` | +0,057 | +0,024 a +0,102 | 15 / 4 |
| frame_accuracy | com `nmfp` | `gated_grid` − `self_similarity` | +0,064 | +0,026 a +0,108 | 14 / 5 |
| frame_accuracy | com `nmfp` | `self_similarity` − `fixed_grid` | −0,008 | −0,073 a +0,059 | 8 / 10 |
| frame_accuracy | com `nmfp` | `self_similarity` − `energy` | +0,227 | +0,141 a +0,319 | 16 / 3 |
| frame_accuracy | com `nmfp` | `fixed_grid` − `energy` | +0,235 | +0,103 a +0,375 | 15 / 4 |
| frame_accuracy | com `dejavu_tuned` | `self_similarity` − `fixed_grid` | +0,000 | −0,068 a +0,070 | 7 / 12 |
| frame_accuracy | com `dejavu_tuned` | `self_similarity` − `energy` | +0,131 | +0,055 a +0,204 | 14 / 4 |
| frame_accuracy | com `chroma` | `self_similarity` − `fixed_grid` | +0,242 | +0,182 a +0,308 | 19 / 0 |
| frame_accuracy | com `chroma` | `self_similarity` − `energy` | +0,016 | −0,077 a +0,120 | 8 / 11 |
| frame_accuracy | sobre `fixed_grid` | `nmfp` − `dejavu_tuned` | +0,100 | +0,029 a +0,187 | 15 / 4 |
| frame_accuracy | sobre `self_similarity` | `nmfp` − `dejavu_tuned` | +0,092 | +0,018 a +0,170 | 15 / 4 |
| frame_accuracy | sobre `energy` | `nmfp` − `dejavu_tuned` | −0,005 | −0,080 a +0,065 | 8 / 10 |
| frame_accuracy | sobre `gated_grid` | `nmfp` − `dejavu_tuned` | +0,109 | +0,033 a +0,202 | 14 / 5 |
| frame_accuracy | sobre `gated_grid` | `nmfp` − `dejavu` | +0,131 | +0,047 a +0,237 | 15 / 4 |
| frame_accuracy | sobre `gated_grid` | `dejavu_tuned` − `dejavu` | +0,022 | +0,004 a +0,042 | 13 / 3 |
| frame_accuracy | sobre `gated_grid` | `dejavu_tuned` − `encodec` | +0,341 | +0,233 a +0,450 | 18 / 1 |
| frame_accuracy | sobre `gated_grid` | `encodec` − `chroma` | +0,086 | −0,039 a +0,205 | 11 / 8 |
| frame_accuracy | sobre `gated_grid` | `encodec` − `imagebind` | +0,135 | +0,027 a +0,239 | 13 / 5 |
| frame_accuracy | sobre `fixed_grid` | `nmfp` − `chroma` | +0,552 | +0,486 a +0,610 | 19 / 0 |
| frame_accuracy | sobre `self_similarity` | `nmfp` − `chroma` | +0,302 | +0,223 a +0,379 | 18 / 1 |
| frame_accuracy | sobre `energy` | `nmfp` − `chroma` | +0,090 | +0,027 a +0,160 | 13 / 6 |

(Itens por comparação: até 19.)
<!-- /mirbench:paper:paired -->

## 5. Como cada número é calculado

Tudo parte de `results/` e `runs/` (gerados pelos comandos `mirbench`) e dos arquivos de `experiments/segmentation_ablation/results/`. Comandos completos em [reproduce.md](reproduce.md).

| Número | Script | Entrada | Saída |
|---|---|---|---|
| F1@0,5 s e F1@3 s | `mirbench bench-segmentation` (`mir_eval.segment.detection`) | vídeo e GT | `results/bench_segmentation_<método>.json` |
| `segment_accuracy` | `mirbench bench-identification` (sobre as fronteiras do GT) | vídeo, catálogo e GT | `results/bench_identification_<método>.json` e `runs/` (detalhe por segmento) |
| Acerto ponderado por tempo e `frame_accuracy` com fronteiras do GT | `paper_tables.py` (`time_accuracy`, `gt_boundary_frame_accuracy`) | `runs/bench_identification_*.json` | blocos `identification-time` e `pipeline-matrix` |
| Heatmap por jogo | `paper_tables.py` (`item_accuracy`) | `results/bench_identification_*.json` | bloco `heatmap` |
| Pipeline: `frame_accuracy` | `mirbench bench-pipeline` (`--runs-dir`) | idem | `results/bench_pipeline_<seg>_<id>.json` e `runs/<seg>_<id>.json` |
| Teto `A*`, decomposição da perda, trechos por item | `ceiling_table.py`, depois `paper_tables.py` | GT e trechos previstos (cache de features do harness) | `ceiling_table.{md,json}` e bloco `ceiling` |
| Razão pipeline/teto | `ceiling_table.py` | `runs/bench_identification_*.json` e `results/bench_pipeline_*.json` | `ceiling_table.md` |
| Diferenças pareadas (seção 4) | `paired_comparisons.py`, via `paper_tables.py` | `results/bench_*.json` e `ceiling_table.json` | bloco `paired` |
| Trechos do GT, duração (mín., mediana, máx.), horas e fração de tempo sem música anotada citados no paper | `dataset_stats.py` | GT dos itens | `dataset_stats.json` |
| Perdas somadas, lacuna do pipeline (seção 3) | soma e diferença de valores das tabelas acima | `ceiling_table.md` | sem script próprio |

**Como o teto é calculado.** Para cada item, o segmentador produz os trechos previstos. Os de `fixed_grid` e `gated_grid` são regenerados pelo próprio harness; os de `energy` e `self_similarity` vêm do cache de features, conferido contra os resultados publicados por `python -m experiments.segmentation_ablation.run check`. O oráculo dá a cada trecho o rótulo de GT que mais tempo ocupa dentro dele (a sobreposição de uma faixa soma os pedaços do GT com o mesmo rótulo; o tempo sem música anotada é um rótulo próprio). A `frame_accuracy` é medida na grade de 1 s até o limite de áudio do item (o menor entre 1.800 s e o fim do último trecho do GT); um segundo que nenhum trecho cobre recebe "sem música" e conta como certo quando o GT também não tem música ali. Os valores são médias dos itens, com IC 95% por bootstrap sobre os itens (10.000 reamostragens, semente 0).

As três perdas somam `1 − A*` com diferença de até 0,002: `A*` é medido na grade de 1 s e as perdas em tempo contínuo. Quando os trechos do GT se sobrepõem, uma perda pode sair levemente negativa e é levada a zero. Exemplo: uma janela de 10 s com 6 s da faixa A, 3 s da B e 1 s sem música anotada perde 3 s de mistura de faixas (a B) e 1 s de mistura silêncio-música; o oráculo rotula A e acerta os outros 6 s.

Verificação: o `ceiling_table.json` versionado foi regenerado em 19/11/2026 com `ceiling_table.py` depois das rodadas com o GT atual.

## Notas

- **Ground truth.** Foi revisado à mão, ouvindo os vídeos, em duas etapas (`docs/gt_revision/`): em 15/11/2026, a partir dos trechos que nenhum identificador acertava, e em 18/11/2026, com 49 trechos em 11 jogos em que a segmentação do `self_similarity` e o `nmfp` (alta confiança) discordavam do GT ou apontavam música em tempo não anotado. Como a anotação manual está sujeita a erro humano, o GT é o melhor referencial disponível e não um oráculo. Na revisão de 15/11 não foram revisados `doom`, `f-zero`, `jurassic-park`, `clock-tower` e `street-fighter-ii`. O `harvest-moon` está fora (GT incorreto; pasta em `dataset\_excluded`) até ser refeito. Resultados de versões anteriores (20 itens, GT original, ou GT de 16/11) não são comparáveis aos daqui.
- **Silêncio fora do GT.** Em 17/11/2026 o silêncio chegou a ser uma classe do GT e do catálogo; em 18/11/2026 saiu (ver `CLAUDE.md`). O GT só tem música, nenhum identificador responde "sem música" e `NO_MUSIC` só aparece como rótulo do tempo que o GT ou os trechos previstos não cobrem.
- **Revisar o GT não exige rodar de novo.** Segmentadores e identificadores nunca veem o GT; `mirbench rescore` repontua as predições gravadas em `runs/` (ver [reproduce.md](reproduce.md)). Só uma mudança de **fronteiras** do GT pede reclassificar aquele item, e foi o que a revisão de 18/11 exigiu: tudo foi regenerado do zero (as rodadas anteriores estão em `results/stale_gt_revision/` e `runs/stale_gt_revision/`).
- **Abstenção por confiança.** A análise de descartar trechos de baixa confiança (`--metric selective`, `confidence_discard.py`, `confidence_normalization.py`) saiu do conjunto de métricas do paper. Os comandos continuam disponíveis, mas as saídas de 16-17/11 foram feitas com o GT anterior, não foram regeneradas e ficam em `experiments/segmentation_ablation/results/stale_gt_revision/`.
- **Separação de fontes.** Não há resultados com separação de fontes nas tabelas: as linhas `cinematic` foram medidas com um GT anterior e ficam em `results/stale_old_gt/` e `runs/stale_old_gt/`.
- **`runs/`** guarda o detalhe por segmento (`gt`, `pred`, `correct`, `confidence`) das rodadas de identificação e de pipeline; `results/` é o resumo que alimenta as tabelas.
