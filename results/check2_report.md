# Check (2) — Winning Conversion Positions (`+1.0` to `+3.0`) & High-Rated Players (`2200+`)

- Total positions analyzed: **2,200** across **881** unique games (`CONDITIONAL_PV2=1` ran `ply 2` on **68.8%** of positions; overlap with Phase 0: **300** games / **40** exact positions)
  - **Winning conversion (`+1.00` to `+3.00` pawns):** **1,200** total across **665** games (**800** stratified 200/band across `<1200`..`2000+` in 436 games, plus **400** extra `2200+`)
  - **High-rated (`2200+`):** **1,497** total (**773** in `2200–2399`, **724** in `2400+`, max Elo = **2918**). *Sampling caveat:* because the PGN dump covers only 6 hours (`2026-10-01 00:00–06:07 UTC`), the 724 `2400+` positions come from only **159 unique players** (up to 5 positions/game), and `high_equal` `2400+` contains only **33** actual blunders.
- **Same-engine evaluation caveat:** Local Stockfish `MultiPV=8` (`250k` nodes, median depth **12**) shares boundary noise with `p0_played_loss`; every table below therefore also reports independent **Lichess server `[%eval]` (`li_d0`)** AUCs. Note also that `blend_bm_el` uses full-dataset percentile ranks (illustrative only, not a point-wise single-position score).

## 1. Winning Conversion Positions (`+1.00` to `+3.00` for Mover)

Stratified sample (`n = 800`, 436 unique games): Stockfish mean win% = **66.9%**; blunder rate (`loss ≥ 10%`): **25.9%** (<1200: 31.0%, 1200-1599: 31.0%, 1600-1999: 21.5%, 2000+: 20.0%); independent Lichess blunder rate (`li_d0 ≥ 10%`): **26.9%**; actual human win rate: **57.5%** (expected score **0.596**).

| Metric | SF AUC ≥10% (95% cluster CI) | **Indep. Lichess AUC ≥10%** | SF AUC ≥15% | AUC <1200 | AUC 1200-1599 | AUC 1600-1999 | AUC 2000+ | Spearman vs loss |
|---|---|---|---|---|---|---|---|---|
| `exp_loss` | **0.808** (0.777–0.838) | **0.777** | 0.805 | 0.818 | 0.772 | 0.819 | 0.815 | 0.427 |
| `blunder_mass` | **0.836** (0.803–0.864) | **0.780** | 0.788 | 0.852 | 0.821 | 0.833 | 0.838 | 0.332 |
| `blend_bm_el` | **0.832** (0.803–0.862) | **0.788** | 0.808 | 0.845 | 0.808 | 0.838 | 0.834 | 0.392 |
| `mistake_mass` | **0.760** (0.724–0.796) | **0.739** | 0.705 | 0.777 | 0.734 | 0.729 | 0.798 | 0.444 |
| `margin5` | **0.664** (0.630–0.702) | **0.651** | 0.666 | 0.679 | 0.672 | 0.632 | 0.644 | 0.042 |
| `gap2` | **0.659** (0.616–0.703) | **0.641** | 0.711 | 0.665 | 0.666 | 0.671 | 0.606 | 0.056 |
| `sharp_lc0cal` | **0.579** (0.534–0.625) | **0.569** | 0.633 | 0.524 | 0.552 | 0.560 | 0.525 | 0.130 |
| `sharp_lc0` | **0.555** (0.507–0.602) | **0.546** | 0.629 | 0.533 | 0.553 | 0.549 | 0.566 | 0.048 |
| `human_eval_gap` | **0.600** (0.557–0.646) | **0.567** | 0.645 | 0.621 | 0.584 | 0.550 | 0.567 | 0.101 |

### Does `exp_loss` separate *easy technical wins* from *hard-to-convert engine wins*?

Within-rating-band quintiles of `exp_loss` across all 1,200 `+1.0..+3.0` positions (240/quintile). *Confounder note:* although coarse band counts match, `elo_diff` (`mover_elo − opp_elo`) still drops from **+66.8** in Q1 to **+15.0** in Q5. Controlling simultaneously for `elo_diff` (`t = +3.13`), `mover_elo` (`t = +4.95`), and `wp_best` (`t = +2.38`) via OLS confirms `p0_exp_loss` remains strongly predictive of lower conversion score (`coef = -0.00586`, **`t = -3.64`**), and restricting to balanced matchups (`|elo_diff| ≤ 50`, n=621) still shows a large drop from Q1/Q2 (**0.636** / **0.726**) to Q5 (**0.512**):

| Quintile | Q1 (Easy win) | Q2 | Q3 | Q4 | Q5 (Minefield `+2.0`) |
|---|---|---|---|---|---|
| Stockfish win% before move | 65.8% | 66.0% | 66.5% | 67.3% | 67.9% |
| Mean `elo_diff` (mover − opp) | +66.8 | +53.1 | +43.3 | +43.7 | +15.0 |
| Blunder rate on this move (`≥10%` drop) | 2.9% | 6.7% | 17.5% | 25.4% | 50.8% |
| Actual human game score (all, n=1,200) | **0.710** | **0.702** | **0.637** | **0.646** | **0.558** |
| Actual human game score (`|elo_diff| ≤ 50`, n=621) | **0.636** | **0.726** | **0.610** | **0.653** | **0.512** |
| Actual outright win rate (`1-0`/`0-1`) | **69.2%** | **66.7%** | **62.5%** | **62.5%** | **53.3%** |

## 2. High-Rated Players (`2200–2399` and `2400+`)

- **Equal positions (`|eval| ≤ 0.50`, 444 unique games):** `2200–2399` (n=500, 37 SF blunders = **7.4%**, ≥5% mistake **16.2%**); `2400+` (n=500, mean Elo **2523**, 33 SF blunders = **6.6%**, Lichess blunders **8.0%**, ≥5% mistake **15.4%**)
- **Winning positions (`+1.0..+3.0`, `2200+`):** n=400, 41 SF blunders = **10.2%**, ≥5% mistake **23.2%**

| Metric | `2200+` Eq SF AUC (95% cluster CI) | **`2200+` Eq Lichess AUC** | `2200–2399` SF AUC | `2400+` SF AUC | **`2400+` Lichess AUC** | `2400+` AUC ≥5% | `2200+` Win SF AUC |
|---|---|---|---|---|---|---|---|
| `exp_loss` | **0.838** (0.788–0.885) | **0.825** | 0.829 | **0.848** | **0.841** | 0.845 | 0.788 |
| `blunder_mass` | **0.885** (0.845–0.920) | **0.835** | 0.865 | **0.910** | **0.856** | 0.786 | 0.848 |
| `blend_bm_el` | **0.873** (0.836–0.911) | **0.846** | 0.858 | **0.889** | **0.863** | 0.839 | 0.828 |
| `exp_loss_cal` | **0.793** (0.732–0.855) | **0.782** | 0.788 | **0.795** | **0.789** | 0.809 | 0.775 |
| `blunder_mass_cal` | **0.878** (0.837–0.916) | **0.826** | 0.862 | **0.895** | **0.846** | 0.780 | 0.827 |
| `mistake_mass` | **0.824** (0.776–0.868) | **0.818** | 0.805 | **0.842** | **0.838** | 0.876 | 0.795 |
| `margin5` | **0.743** (0.689–0.798) | **0.741** | 0.736 | **0.750** | **0.738** | 0.716 | 0.694 |
| `gap2` | **0.645** (0.565–0.718) | **0.653** | 0.686 | **0.596** | **0.619** | 0.666 | 0.680 |
| `sharp_lc0cal` | **0.572** (0.496–0.638) | **0.570** | 0.614 | **0.576** | **0.584** | 0.601 | 0.526 |
| `sharp_lc0` | **0.603** (0.538–0.674) | **0.613** | 0.587 | **0.619** | **0.617** | 0.598 | 0.574 |
| `human_eval_gap` | **0.480** (0.403–0.574) | **0.508** | 0.515 | **0.439** | **0.483** | 0.535 | 0.545 |

### Probability calibration above Maia-2's `2000+` Elo ceiling (Equal positions)

Because Maia-2 clamps ratings `≥ 2000` into a single `2000+` skill bucket, raw `blunder_mass` over-predicts blunders at `2200–2399` (+4.2 pp) and `2400+` (+3.6 pp). Naive power sharpening (`p ** γ`, `γ = 1 + (Elo − 2000)/500`) lowers mean predicted rates, **but degrades discrimination** (`2400+` `exp_loss` AUC drops `0.848 → 0.795`, `blunder_mass` drops `0.910 → 0.895`) because raising `p ** γ` amplifies 2000-level human traps whenever a trap is Maia's top move. Note: `2000–2199` below comes from Phase 0 `data/metrics.jsonl`, which did not compute `blunder_mass_cal` (previously misreported as equal to raw `blunder_mass`).

| Rating Tier | n | Observed Blunder Rate (`≥10%`) | Raw `blunder_mass` Mean | Power-Sharpened `blunder_mass_cal` Mean |
|---|---|---|---|---|
| **2000–2199** | 313 | **11.5%** | 11.8% | — *(not computed in Phase 0)* |
| **2200–2399** | 500 | **7.4%** | 11.6% | **10.0%** |
| **2400+** | 500 | **6.6%** | 10.2% | **7.4%** |

### Calibration in Winning Positions (`+1.0..+3.0`, stratified `n = 800`)

Unlike equal positions (where raw `blunder_mass` under-predicts below 1600), in `+1..+3` winning positions raw `blunder_mass` systematically **over-predicts** across bands, especially at `2000+`:

| Rating Band | n | Observed Blunder % | Raw `blunder_mass` Mean | Observed Avg Loss | Predicted `exp_loss` |
|---|---|---|---|---|---|
| <1200 | 200 | 31.0% | 33.3% | 11.17% | 11.16% |
| 1200-1599 | 200 | 31.0% | 31.2% | 8.94% | 8.89% |
| 1600-1999 | 200 | 21.5% | 24.6% | 6.76% | 7.14% |
| 2000+ | 200 | 20.0% | 27.4% | 5.02% | 7.88% |
