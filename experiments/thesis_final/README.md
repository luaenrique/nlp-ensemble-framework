# Material final da dissertação

Tudo em `k_drift = 3`, config manchete `J/gl/JSD/W100`, grid completo
(44 streams x 16 configurações x 5 seeds = 3520 runs, sem pendência).

No Overleaf: coloque `figures/` no `\graphicspath` e dê `\input` nas tabelas.

```latex
\usepackage{graphicx,booktabs}
\graphicspath{{figures/}{figures/stream_evolution/}}
```

## tables/

| arquivo | label | o que mostra |
|---|---|---|
| `table_main_kd3.tex` | `tab:main-kd3` | **resultado principal**, por família e regime |
| `table_all_datasets_kd3.tex` | `tab:all_datasets` | top-5 configurações por bloco |
| `table_selection.tex` | `tab:selection` | global vs per-class convex hull, pareado |
| `table_detector_ablation.tex` | `tab:detector-ablation` | kd3 vs kd5, o lever dominante |
| `table_timing_kd3.tex` | `tab:timing` | tempo por run e por instância, speedup |
| `table_labels.tex` | `tab:labels` | custo de rotulagem |
| `table_cost.tex` | `tab:cost` | tempo, pico de memória e RAM-hours |
| `table_adaptation_cost.tex` | `tab:adaptation-cost` | frequência de adaptação |
| `tab_streams_kd3.tex` | `tab:streams_*` | resultado por stream (3 tabelas) |
| `tab_grid_airbnb.tex` | `tab:grid_airbnb` | as 16 configurações no Airbnb |
| `tab_top5_datasets.tex` | `tab:top5_datasets` | top-5 por família |

## figures/

| arquivo | label | o que mostra |
|---|---|---|
| `fig_traces_airbnb` | `fig:traces_airbnb` | macro-F1 ao longo do stream, 3 regimes |
| `fig_traces_yelp2c` | `fig:traces_yelp2c` | idem, Yelp binário |
| `fig_traces_yelp5c` | `fig:traces_yelp5c` | idem, Yelp 5 classes |
| `fig_traces_tech` | `fig:traces_tech` | TechNonTech, as duas configurações |
| `fig_detector_kd3_kd5` | `fig:detector` | kd3 vence kd5 em 44/44 streams |
| `fig_top5_kd3_all` | `fig:top5` | top-5 vs baseline vs benchmark |
| `fig_deltas` | `fig:deltas` | ganho sobre o baseline e distância ao benchmark |
| `fig_cd_kd3` | `fig:cd` | diferença crítica, Friedman + Nemenyi |
| `fig_exec_time_kd3` | `fig:exec_time` | tempo de parede por método |
| `fig_streams_*` | `fig:streams_*` | um painel por regime, uma linha por subset |

`figures/stream_evolution/` tem a evolução detalhada: `avg_<família>` (média de
subsets e seeds) e `per_<família>_<regime>` (um painel por subset).

## text/

| arquivo | o que é |
|---|---|
| `results_analysis.tex` | seção de resultados e discussão, em inglês |
| `appendix_results.tex` | apêndice de resultados suplementares |
| `figures_thesis.tex` | ambientes `figure` do capítulo |
| `methodology_efficiency.tex` | subseção de métricas de custo computacional |

## Números que mudaram e aparecem no resumo, introdução e conclusão

- **Speedup**: 2,8x a 10x conforme o dataset. A faixa antiga, 2,9 a 5,3x, era de
  `k_drift=5`.
- **Rótulos**: 6,4% a 33,4% do stream. Essa faixa não mudou.
- **Memória**: perdemos para o benchmark, 16x no pico e 2,3 a 7,3x em RAM-hours.
  A causa é configuração e não a estratégia: Jina-v2 137M contra MiniLM-L6 22M,
  batch 16 contra 8, `max_seq_length` 512 contra 128. O baseline sem adaptar já
  atinge 7,8 GB, então a adaptação responde por 4,3 GB dos 12,0.
- **Yelp**: os resultados aqui são de `k_drift=3` e diferem do artigo do SAC, que
  só tinha `k_drift=5` pronto. Vale uma frase apontando para
  `tab:detector-ablation`, que explica a diferença.

## Pendente, decisão sua

O diagrama de diferença crítica `fig_cd_individualized` (de
`make_cd_individualized.py`) não está aqui: ele compara configurações e ainda
está em working tree, esperando você decidir entre manter `k_drift=5` no Yelp,
como seu orientador validou, ou trocar para `k_drift=3`, coerente com todo o
resto. O `fig_cd_kd3` que está nesta pasta é outro: compara os três métodos
(proposto, baseline e benchmark) e já está em `k_drift=3`.

## Como regerar

```bash
python experiments/make_thesis_tables.py
python experiments/make_table_all_datasets.py
python experiments/make_table_selection.py
python experiments/make_table_timing.py
python experiments/make_table_labels.py
python experiments/make_table_cost.py
python experiments/make_traces.py
python experiments/make_stream_evolution.py
python experiments/make_thesis_figs.py
python experiments/make_appendix.py
```
