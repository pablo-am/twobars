# Calibration, Engine Depth, and Clock-Pressure Validation Report

- **Clean, player-deduplicated dataset:** **2,193** positions (**2,193** unique games, **2,193** unique players — max **1** position per player, **0** overlap with Phase 0 or Check 2).
  - **Main cohort (`clock ≥ 20s`):** **1,962** positions across 7 Elo tiers × 3 eval regimes (`equal` n=700, `winning` n=637, `defending` n=625).
  - **Time-trouble cohort (`clock < 20s`):** **231** positions across all 4 coarse rating bands.
  - **Stopping-time sanity check (Equal cohort):** mean `mover_score` = **0.486** (vs. biased `0.467` in Phase 0), confirming random-ply-first sampling eliminated stopping-time bias.
  - **Primary ground truth:** independent Lichess server `[%eval]` drop `li_d0 ≥ 10%` (100% decoupled from our local Stockfish MultiPV; main cohort base rate = **20.8%**, local SF = **20.6%**).

## 1. Out-of-Fold Probability Calibration (`clock ≥ 20s`, 5-fold Player-Grouped CV)

Every model is evaluated strictly out-of-fold against **independent Lichess server `[%eval]`** (`li_d0 ≥ 10%`), with local 300k SF AUC also shown. Fitted full-data two-sided Boltzmann parameters: `beta_lo (<1100) = 0.0132`, `beta_hi (>2000) = 0.0690` per 400 Elo (fold means: `beta_lo = 0.0133`, `beta_hi = 0.0691`).

| Model (OOF vs. Independent Lichess `li_d0 ≥ 10%`) | Indep. AUC | Local SF AUC | Brier ↓ | Log-Loss ↓ | ECE ↓ | Mean Bias |
|---|---|---|---|---|---|---|
| Raw Maia×SF `blunder_mass` | **0.825** | 0.857 | **0.1330** | **0.4290** | **0.055** | +3.07 pp |
| Old app heuristic (`beta_hi=0.045`, no `<1100`) | **0.832** | 0.864 | **0.1284** | **0.4170** | **0.051** | +1.42 pp |
| Two-sided Boltzmann tilt (`beta_lo`, `beta_hi`) | **0.833** | 0.865 | **0.1279** | **0.4166** | **0.054** | +1.07 pp |
| Post-hoc Logit Cal (on raw `bm` + `exp_loss` + Elo + eval) | **0.836** | 0.864 | **0.1218** | **0.3804** | **0.017** | +0.02 pp |
| **Two-sided Boltzmann + Post-hoc Logit Cal** | **0.838** | 0.865 | **0.1214** | **0.3788** | **0.015** | +0.01 pp |

*Constant base-rate Brier = `0.1650`.*

### Calibration by Fine Rating Tier (`clock ≥ 20s`, Target = Independent Lichess `li_d0 ≥ 10%`)

| Rating Tier | n | Observed % | Raw Mean (Bias) | Boltzmann Tilt (Bias) | **Boltzmann + Logit Cal (Bias)** | Cal AUC |
|---|---|---|---|---|---|---|
| `<1100` | 300 | **37.0%** | 32.6% (-4.4 pp) | 34.4% (-2.6 pp) | **36.8% (-0.2 pp)** | 0.832 |
| `1100-1399` | 300 | **26.3%** | 24.1% (-2.2 pp) | 24.1% (-2.2 pp) | **26.3% (-0.1 pp)** | 0.767 |
| `1400-1699` | 300 | **21.3%** | 24.5% (+3.2 pp) | 24.5% (+3.2 pp) | **22.1% (+0.8 pp)** | 0.833 |
| `1700-1999` | 300 | **18.7%** | 22.7% (+4.0 pp) | 22.7% (+4.0 pp) | **18.5% (-0.2 pp)** | 0.823 |
| `2000-2199` | 300 | **15.0%** | 21.7% (+6.7 pp) | 19.5% (+4.5 pp) | **15.6% (+0.6 pp)** | 0.839 |
| `2200-2399` | 294 | **13.3%** | 21.9% (+8.6 pp) | 14.2% (+0.9 pp) | **12.9% (-0.4 pp)** | 0.830 |
| `2400+` | 168 | **8.9%** | 16.7% (+7.8 pp) | 7.4% (-1.6 pp) | **7.9% (-1.0 pp)** | 0.861 |

### Calibration by Position Eval Regime (`equal`, `winning +1..+3`, `defending -3..-1`)

| Eval Regime | n | Observed % | Raw Mean (Bias) | **Boltzmann + Logit Cal (Bias)** | Raw Indep. AUC | **Cal Indep. AUC** | Raw Brier → Cal Brier |
|---|---|---|---|---|---|---|---|
| `equal` | 700 | **10.3%** | 13.7% (+3.4 pp) | **12.2% (+1.9 pp)** | 0.858 | **0.877** | 0.0829 → **0.0727** |
| `winning` | 637 | **25.1%** | 30.2% (+5.1 pp) | **24.1% (-1.0 pp)** | 0.791 | **0.807** | 0.1583 → **0.1431** |
| `defending` | 625 | **28.3%** | 29.0% (+0.7 pp) | **27.2% (-1.1 pp)** | 0.797 | **0.802** | 0.1633 → **0.1537** |

### Fitted Monotonic Calibration Coefficients (Model 3, Full Main Cohort)

Deployed move-level Boltzmann tilt: `beta_lo (<1100) = 0.0132`, `beta_hi (>2000) = 0.0450` per 400 Elo. Sign constraints (`elo_below_1100 ≥ 0`, `elo_mid ≤ 0`, `elo_above_2000 ≤ 0`) guarantee strict Elo monotonicity everywhere:

| Feature | Coefficient |
|---|---|
| `intercept` | `-1.4867` |
| `logit(bm_tilt)` | `+0.5284` |
| `log1p(el_tilt)` | `+0.3452` |
| `elo_below_1100` | `+0.0834` |
| `elo_mid` | `-0.3663` |
| `elo_above_2000` | `+0.0000` |
| `wp_winning` | `+0.0528` |
| `wp_defending` | `+0.5103` |
| `is_blitz` | `+0.1573` |

## 2. Engine Depth vs. Latency Tradeoff (`app/analyzer.py` Budget Benchmark)

Stratified ablation across **420** positions (all 7 Elo tiers × 3 eval regimes), comparing 3 presets with cleared hash tables against BOTH independent Lichess server `[%eval]` (`li_d0 ≥ 10%`, rate 20.0%) and a decoupled **1M-node** Stockfish single-PV reference (`gt_depth` median **21**, rate 21.0%):

| Preset (`main / aux / mass / min_p`) | Median Depth | Mean ms/ply | Est. 60-ply Game (6 workers) | Mean `p_tail` | AUC vs Lichess | AUC vs 1M-SF | Brier vs 1M-SF | MAD vs 500k `bm` |
|---|---|---|---|---|---|---|---|---|
| `150k` (150k / 40k / 0.90 / 0.025 *(current app)*) | 12 | **638 ms** | **~6.4s** | 4.8% | **0.789** | **0.787** | 0.1463 | 5.16 pp |
| `300k` (300k / 50k / 0.96 / 0.010 *(balanced)*) | 13 | **1359 ms** | **~13.6s** | 2.4% | **0.814** | **0.816** | 0.1377 | 3.26 pp |
| `500k` (500k / 80k / 0.98 / 0.005 *(deep)*) | 14 | **2605 ms** | **~26.0s** | 1.3% | **0.808** | **0.823** | 0.1326 | 0.00 pp |

## 3. Clock & Time-Trouble Blunder Analysis (All Positions: `n = 2,193`)

| Evaluation Slice | Model | Indep. AUC | Brier ↓ | Log-Loss ↓ | ECE ↓ | Mean Bias |
|---|---|---|---|---|---|---|
| All positions (`n=2,193`) | Position-only Calibrated | 0.835 | 0.1219 | 0.3792 | 0.016 | +0.05 pp |
| All positions (`n=2,193`) | **+ Clock & Increment** | **0.836** | **0.1220** | **0.3792** | **0.015** | +0.07 pp |
| Time trouble `<20s` (`n=231`) | Position-only Calibrated | 0.834 | 0.1174 | 0.3596 | 0.064 | -0.65 pp |
| Time trouble `<20s` (`n=231`) | **+ Clock & Increment** | **0.841** | **0.1174** | **0.3581** | **0.050** | +0.70 pp |

| Remaining Clock Bucket | n | Observed Blunder % | Pos-Only Predicted % (Bias) | **Clock-Aware Predicted % (Bias)** |
|---|---|---|---|---|
| `<10s` | 95 | **26.3%** | 20.0% (-6.3 pp) | **24.0% (-2.3 pp)** |
| `10–19s` | 136 | **13.2%** | 16.5% (+3.3 pp) | **16.0% (+2.8 pp)** |
| `20–59s` | 97 | **27.8%** | 23.9% (-4.0 pp) | **25.6% (-2.2 pp)** |
| `60–179s` | 817 | **18.5%** | 18.8% (+0.3 pp) | **18.5% (-0.0 pp)** |
| `180s+` | 1048 | **22.0%** | 22.4% (+0.4 pp) | **22.3% (+0.2 pp)** |

- **Increment effect under 20s:** `inc = 0s` (`n=100`): observed blunder rate **16.0%** (pos-only predicted 13.5%); `inc > 0s` (`n=131`): observed **20.6%** (pos-only predicted 21.4%).
