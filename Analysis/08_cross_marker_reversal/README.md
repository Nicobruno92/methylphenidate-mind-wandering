# 08 Cross-marker signature reversal (exploratory)

Tests whether the methylphenidate effect opposes the mind-wandering effect across markers: for every confirmatory H3 marker it harvests the additive treatment and mental-state
coefficients of the winning model (`M1_additive`, or `M2_interaction` when `M2_vs_M1` is significant) and correlates the MPH effect with each state's effect across markers.

| Script | Does |
|---|---|
| `01_signature_reversal.py` | Harvests betas from the confirmatory model outputs of stages 04-07 (`betas_long.csv`), correlates MPH vs state effects with permutation tests, writes `correlation_results.csv`, `correlation_difference_tests.csv` and the per-state panels |
| `02_main_effects_heatmap.py` | Heatmap of the winning-model additive effects for all confirmatory markers (reads `betas_long.csv`; refits nothing) |
| `03_summary_figure.py` | Combines heatmap and reversal panels |

Markers analysed with a binomial/beta-binomial GLMM are shown with their t-values and excluded from the correlation (their coefficients are on a different scale). `config.yaml` lists markers, paths and options.
This analysis is **exploratory**; run it after stages 04-07 are complete.
