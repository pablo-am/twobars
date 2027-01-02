# Check (1) — Multi-Threshold Severity & Multi-Move Horizon Results

- Matched games with Lichess multi-move `[%eval]` trajectories: **2,400 / 2,400** (2-turn horizon available: **2,384**, 3-turn horizon available: **2,343**)
- How often both humans followed Stockfish's exact top PV line for 2 plies (`ply 0` + `ply 1`): **12.5%** (300 / 2400)
- *Note:* `blend_bm_el` averages full-dataset percentile ranks (`rank(pct=True)`), so it is an illustrative reference rather than a deployable single-position formula.

## A. Threshold Sweep on Move 0 (Stockfish `played_loss ≥ T` win%)

Base rates: `≥5%`: **30.1%** (722), `≥10%`: **19.8%** (475), `≥15%`: **14.5%** (347), `≥20%`: **11.5%** (276), `≥30%`: **7.8%** (186)

| Metric | Description | AUC ≥5% | AUC ≥10% | AUC ≥15% | AUC ≥20% | AUC ≥30% | Mean AUC | Spearman vs loss |
|---|---|---|---|---|---|---|---|---|
| `blunder_mass` | Maia P(loss ≥ 10%) | 0.795 | 0.880 | 0.869 | 0.864 | 0.841 | **0.850** | **0.374** |
| `exp_loss` | Maia E[win% loss] | 0.842 | 0.861 | 0.872 | 0.879 | 0.865 | **0.864** | **0.521** |
| `mistake_mass` | Maia P(loss ≥ 5%) | 0.867 | 0.826 | 0.809 | 0.801 | 0.777 | **0.816** | **0.467** |
| `blend_bm_el` | 50/50 batch rank blend (illustrative; not point-wise) | 0.830 | 0.878 | 0.877 | 0.878 | 0.859 | **0.865** | **0.468** |
| `tightrope2` | 2-turn PV P(≥1 blunder) | 0.776 | 0.840 | 0.832 | 0.827 | 0.803 | **0.816** | **0.337** |
| `tightrope2_el` | 2-turn PV sum of exp_loss | 0.800 | 0.830 | 0.839 | 0.848 | 0.833 | **0.830** | **0.416** |
| `margin5` | SF MultiPV narrowness (−margin5) | 0.676 | 0.700 | 0.716 | 0.716 | 0.727 | **0.707** | **0.052** |
| `sharp_lc0cal` | Lc0 Elo-rescaled WDL sharpness | 0.654 | 0.661 | 0.647 | 0.638 | 0.646 | **0.649** | **0.251** |
| `sharp_lc0` | Lc0 raw WDL sharpness | 0.613 | 0.605 | 0.585 | 0.558 | 0.544 | **0.581** | **0.144** |

### Cross-check against independent Lichess server `[%eval]` on Move 0 (`li_d0 ≥ T`)

| Metric | Lichess AUC ≥5% | Lichess AUC ≥10% | Lichess AUC ≥15% | Lichess AUC ≥20% | Lichess AUC ≥30% | Spearman vs `li_d0` |
|---|---|---|---|---|---|---|
| `blunder_mass` | 0.787 | 0.859 | 0.863 | 0.859 | 0.837 | 0.414 |
| `exp_loss` | 0.826 | 0.860 | 0.868 | 0.870 | 0.858 | 0.527 |
| `mistake_mass` | 0.831 | 0.830 | 0.807 | 0.796 | 0.772 | 0.492 |
| `blend_bm_el` | 0.819 | 0.868 | 0.873 | 0.871 | 0.854 | 0.491 |
| `tightrope2` | 0.773 | 0.825 | 0.833 | 0.829 | 0.811 | 0.380 |
| `tightrope2_el` | 0.790 | 0.828 | 0.844 | 0.847 | 0.840 | 0.437 |
| `margin5` | 0.652 | 0.697 | 0.715 | 0.726 | 0.726 | 0.119 |
| `sharp_lc0cal` | 0.660 | 0.656 | 0.631 | 0.625 | 0.627 | 0.264 |
| `sharp_lc0` | 0.623 | 0.603 | 0.569 | 0.551 | 0.537 | 0.179 |

## B. Multi-Move Horizon Test (Mover's Next 1, 2, and 3 Actual Moves in the Game)

- Cumulative ≥10% blunder rates (Lichess server eval): **1 move**: 20.4% (n=2384), **within 2 moves**: 33.1% (n=2384), **within 3 moves**: 43.2% (n=2343)
- Conditional future blunder after surviving Move 1 (`li_d0 < 10%`): **Move 2 blunder**: 15.9% (n=1898; on exact PV line: n=298, rate=15.8%); **Move 2 or 3 blunder**: 28.9% (n=1873)

| Metric | 1-Move Blunder AUC | 2-Move Blunder AUC | 3-Move Blunder AUC | 3-Move Total Loss $\rho$ | Turn-2 Blunder \| Survived Turn 1 (All) | Turn-2 Blunder \| Exact PV Followed |
|---|---|---|---|---|---|---|
| `blunder_mass` | 0.860 | **0.786** | **0.759** | 0.454 | 0.643 | 0.671 |
| `exp_loss` | 0.861 | **0.785** | **0.755** | 0.483 | 0.639 | 0.630 |
| `mistake_mass` | 0.832 | **0.768** | **0.742** | 0.453 | 0.641 | 0.608 |
| `blend_bm_el` | 0.869 | **0.795** | **0.768** | 0.490 | 0.653 | 0.657 |
| `tightrope2` | 0.825 | **0.784** | **0.764** | 0.457 | 0.680 | 0.843 |
| `tightrope2_el` | 0.828 | **0.784** | **0.759** | 0.477 | 0.677 | 0.818 |
| `margin5` | 0.695 | **0.674** | **0.663** | 0.255 | 0.616 | 0.604 |
| `sharp_lc0cal` | 0.658 | **0.667** | **0.677** | 0.342 | 0.646 | 0.689 |
| `sharp_lc0` | 0.606 | **0.612** | **0.603** | 0.217 | 0.598 | 0.600 |
| `p2_blunder_mass (alone)` | 0.689 | **0.685** | **0.678** | 0.322 | 0.641 | 0.846 |
| `p2_exp_loss (alone)` | 0.676 | **0.675** | **0.662** | 0.304 | 0.638 | 0.850 |
