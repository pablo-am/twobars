# Phase 0 — Which indicator predicts human errors in roughly equal positions?

- Positions analyzed: **2,400** across **2,125** unique games (Lichess server eval within ±0.50, ply ≥ 12, mover clock ≥ 20s; sourced from a 6-hour slice of player-analyzed games on `2026-10-01 00:00–06:07 UTC`)
- Engine & search caveats: local Stockfish 19 `MultiPV=8` at `250k` nodes total (median depth **12**, min **9**), evaluated statelessly from FEN (no threefold-repetition history); Lc0 WDL ran at `24` nodes. See `results/check1_thresholds_horizons.md` for independent Lichess server `[%eval]` cross-checks.
- Strict Stockfish-verified equal subset (`40% ≤ SF win% ≤ 60%`): **2,389** (99.5% of sample)
- Ground-truth target: the human's actual played move lost **≥ 10 win%** (blunder). Overall base rate: **19.8%** (mistake ≥ 5 win%: **30.1%**)
- By rating band: **<1200**: n=600, blunder 32.5%; **1200-1599**: n=600, blunder 23.2%; **1600-1999**: n=600, blunder 14.7%; **2000+**: n=600, blunder 8.8%
- Time controls: blitz: 1468, rapid: 906, classical: 26

## 1. Single-metric predictive power (blunder ≥ 10 win% on the next move)

AUC 0.500 = random, 1.000 = perfect. 95% CIs are **game-clustered bootstrap** CIs (grouped by `game_id`). *Strict =0* checks AUC where Stockfish MultiPV confirms `40% ≤ win% ≤ 60%`. Note: `sharp_lc0cal` feeds average Elo into `WDLCalibrationElo` (ρ = −0.80 with Elo), inflating its pooled AUC (`0.661`) well above its within-band AUCs (`0.579–0.607`).

| Metric | Family | AUC all (95% cluster CI) | Strict =0 AUC | AUC <1200 | AUC 1200-1599 | AUC 1600-1999 | AUC 2000+ | Spearman vs loss | Safest 10% | Top-10% danger |
|---|---|---|---|---|---|---|---|---|---|---|
| `blunder_mass` | C human×SF | **0.880** (0.862–0.895) | 0.879 | 0.855 | 0.875 | 0.867 | 0.898 | 0.374 | 3.3% | 76.7% |
| `exp_loss` | C human×SF | **0.861** (0.842–0.877) | 0.862 | 0.830 | 0.853 | 0.852 | 0.877 | 0.521 | 0.8% | 70.4% |
| `tightrope2` | D tightrope | **0.840** (0.819–0.856) | 0.838 | 0.800 | 0.831 | 0.837 | 0.857 | 0.337 | 2.1% | 61.3% |
| `tightrope2_el` | D tightrope | **0.830** (0.809–0.846) | 0.829 | 0.788 | 0.804 | 0.841 | 0.849 | 0.416 | 0.4% | 61.7% |
| `mistake_mass` | C human×SF | **0.826** (0.806–0.844) | 0.826 | 0.794 | 0.826 | 0.805 | 0.853 | 0.467 | 1.7% | 56.2% |
| `margin5` | B narrowness | **0.700** (0.675–0.722) | 0.699 | 0.661 | 0.712 | 0.720 | 0.706 | 0.052 | 6.2% | 39.6% |
| `sharp_lc0cal` | A decisiveness | **0.661** (0.633–0.690) | 0.662 | 0.579 | 0.581 | 0.579 | 0.607 | 0.251 | 12.9% | 42.1% |
| `gap2` | B narrowness | **0.653** (0.625–0.679) | 0.650 | 0.654 | 0.644 | 0.664 | 0.645 | 0.080 | 10.8% | 32.1% |
| `maia_top_loss` | C human model | **0.630** (0.596–0.661) | 0.627 | 0.603 | 0.625 | 0.614 | 0.724 | 0.415 | 13.8% | 69.6% |
| `maia_entropy` | C human model | **0.622** (0.594–0.647) | 0.624 | 0.634 | 0.570 | 0.540 | 0.640 | 0.352 | 5.8% | 32.1% |
| `lc0_decisive` | A decisiveness | **0.613** (0.581–0.640) | 0.609 | 0.584 | 0.627 | 0.607 | 0.637 | 0.136 | 20.4% | 43.3% |
| `sharp_lc0` | A decisiveness | **0.605** (0.574–0.634) | 0.605 | 0.584 | 0.610 | 0.602 | 0.621 | 0.144 | 19.6% | 39.6% |
| `human_eval_gap` | G human eval | **0.602** (0.574–0.633) | 0.602 | 0.620 | 0.599 | 0.563 | 0.497 | 0.107 | 15.4% | 33.3% |
| `depth_wp_range` | E search | **0.579** (0.549–0.606) | 0.575 | 0.565 | 0.589 | 0.581 | 0.571 | 0.048 | 17.5% | 30.0% |
| `maia_p_best` | C human model | **0.557** (0.531–0.583) | 0.558 | 0.544 | 0.560 | 0.516 | 0.609 | 0.377 | 5.4% | 17.1% |
| `only_move` | B narrowness | **0.536** (0.518–0.554) | 0.535 | 0.541 | 0.542 | 0.537 | 0.491 | -0.092 | 17.9% | 31.2% |
| `fragility` | F structure | **0.530** (0.504–0.556) | 0.527 | 0.503 | 0.587 | 0.567 | 0.512 | -0.007 | 9.6% | 18.3% |
| `n_legal` | 0 baseline | **0.526** (0.494–0.553) | 0.527 | 0.546 | 0.553 | 0.535 | 0.531 | 0.091 | 12.5% | 21.2% |
| `abs_eval` | 0 baseline | **0.512** (0.481–0.543) | 0.505 | 0.515 | 0.528 | 0.509 | 0.498 | 0.028 | 25.0% | 28.3% |
| `low_clock` | 0 baseline | **0.479** (0.449–0.509) | 0.477 | 0.519 | 0.515 | 0.524 | 0.553 | -0.067 | 17.9% | 21.2% |
| `sharp_sf_wdl` | A decisiveness | **0.452** (0.423–0.479) | 0.447 | 0.483 | 0.457 | 0.404 | 0.441 | 0.030 | 21.2% | 18.8% |
| `depth_changes` | E search | **0.399** (0.375–0.428) | 0.400 | 0.411 | 0.386 | 0.425 | 0.421 | 0.002 | 19.6% | 8.8% |

### Probability calibration of `blunder_mass` (overall and by rating tier)

Overall, `blunder_mass` predicts **16.7%** mean blunder probability vs. **19.8%** observed (Brier = **0.1031** vs. constant base-rate Brier = **0.1587**). However, that pooled average masks opposite-sign biases at both ends of Maia-2's `[<1100, ≥2000]` Elo clamp (plus ~0.8 pp downward bias below 1600 from assigning the 8th-best move's `tail_loss` to un-evaluated `p < 2%` moves):

| Rating Tier | n | Observed Blunder % | Predicted `blunder_mass` | Bias | Brier (vs Base) |
|---|---|---|---|---|---|
| <1100 (clamp) | 386 | 36.3% | 25.3% | -10.9 pp | 0.158 (0.231) |
| 1100–1199 | 214 | 25.7% | 20.6% | -5.1 pp | 0.139 (0.191) |
| 1200–1399 | 277 | 24.5% | 20.1% | -4.5 pp | 0.102 (0.185) |
| 1400–1599 | 323 | 22.0% | 18.4% | -3.6 pp | 0.121 (0.171) |
| 1600–1799 | 333 | 16.2% | 15.1% | -1.1 pp | 0.097 (0.136) |
| 1800–1999 | 267 | 12.7% | 10.3% | -2.5 pp | 0.078 (0.111) |
| 2000–2199 | 313 | 11.5% | 11.8% | +0.3 pp | 0.071 (0.102) |
| 2200+ (clamp) | 287 | 5.9% | 10.2% | +4.3 pp | 0.050 (0.056) |

## 2. Added value on top of context (game-grouped 5-fold CV)

Baseline 5-fold **`StratifiedGroupKFold` (grouped by `game_id`)** logistic model (`rating + clock + n_legal + |eval| + blitz`, with `log1p`-clipped `jk_sharpness` to prevent `1e8` scaling distortion): **AUC 0.682**

| Added metric | 5-fold GroupCV AUC | Δ vs baseline |
|---|---|---|
| `blunder_mass` | 0.878 | +0.196 |
| `exp_loss` | 0.857 | +0.175 |
| `tightrope2` | 0.847 | +0.165 |
| `mistake_mass` | 0.833 | +0.151 |
| `tightrope2_el` | 0.828 | +0.146 |
| `margin5` | 0.764 | +0.082 |
| `maia_top_loss` | 0.761 | +0.079 |
| `depth_changes` | 0.705 | +0.023 |
| `gap2` | 0.704 | +0.021 |
| `sharp_lc0` | 0.701 | +0.019 |
| `maia_entropy` | 0.697 | +0.015 |
| `lc0_decisive` | 0.697 | +0.014 |
| `human_eval_gap` | 0.695 | +0.013 |
| `depth_wp_range` | 0.692 | +0.010 |
| `maia_p_best` | 0.691 | +0.009 |
| `only_move` | 0.691 | +0.009 |
| `sharp_lc0cal` | 0.685 | +0.003 |
| `sharp_sf_wdl` | 0.681 | -0.001 |
| `fragility` | 0.681 | -0.002 |
| *all metrics combined* | **0.874** | **+0.192** |

## 3. Game-level outcomes: decisiveness confounding & practical burden

### A. Does WDL sharpness predict decisive games beyond game phase? (No — confounded)

Only **92 / 2,400** positions (**3.8%**) ended in a draw, predominantly in late simplified endgames. Simply counting pieces on the board (`n_pieces`, AUC **0.760**) or using `-ply` (AUC **0.758**) outperforms every engine WDL sharpness metric, and adding WDL sharpness to a `n_pieces + ply + elo` baseline (**GroupCV AUC 0.765**) yields **no positive gain** (`p0_sharp_sf_wdl` alone correlates at ρ = **+0.930** with piece count):

| Metric | Pooled AUC (`decisive`) | GroupCV AUC with `n_pieces + ply + elo` | Δ vs phase baseline | Spearman vs mover score |
|---|---|---|---|---|
| `n_pieces` *(trivial baseline)* | **0.760** | 0.765 *(baseline)* | — | — |
| `-ply` *(trivial baseline)* | **0.758** | 0.765 *(baseline)* | — | — |
| `sharp_lc0cal` | 0.741 | 0.758 | -0.007 | -0.035 |
| `sharp_sf_wdl` | 0.737 | 0.764 | -0.001 | -0.012 |
| `sharp_lc0` | 0.717 | 0.748 | -0.017 | -0.026 |
| `lc0_decisive` | 0.714 | 0.753 | -0.012 | -0.026 |
| `exp_loss` | 0.597 | 0.756 | -0.009 | -0.098 |
| `blunder_mass` | 0.539 | 0.746 | -0.019 | -0.071 |
| `tightrope2` | 0.542 | 0.756 | -0.009 | -0.085 |
| `human_eval_gap` | 0.487 | 0.771 | +0.006 | -0.082 |
| `fragility` | 0.575 | 0.764 | -0.001 | -0.015 |
| `margin5` | 0.455 | 0.762 | -0.003 | +0.006 |

### B. Practical burden at equal eval (`40–60%` SF win%): mover burden works; PV-based opponent burden does not

Three methodological caveats govern game-score comparisons on this sample:
1. **Stopping-time selection bias:** Overall mean mover score is **0.467** (not `0.500`), because sampling uniformly from `|eval| ≤ 50` plies over-samples the terminal equal ply on which the eventual loser blunders (non-terminal equal plies average exactly `0.500`; terminal equal plies average `0.309`).
2. **Opponent PV-1 burden (`p1_exp_loss`) is not statistically significant:** Spearman vs. mover score is **+0.015** (OLS `coef = +0.00189`, **`t = +1.16`**), because `p1` assumes the human plays Stockfish's exact top move `pv[0]`, which happens only **32.6%** of the time. By contrast, the mover's own immediate burden (`p0_exp_loss`) strongly lowers game score (Spearman **-0.096**, OLS `coef = -0.00625`, **`t = -4.07`** after controlling for `wp_best − 50` [`t = +3.24`] and `elo_diff` [`t = +4.48`]).
3. **Unadjusted `asym_exp_loss` (`p0 − p1`, ρ = -0.087) is confounded by `elo_diff`:** Because `p0` uses `mover_elo` and `p1` uses `opp_elo`, subtracting them sorts weaker movers into Q5 (mean `elo_diff` shifts from **+14.9** in Q2 to **-23.7** in Q5).

Within-rating-band quintiles of **mover's immediate burden (`p0_exp_loss`)** on strict `40–60%` SF positions (sample baseline score = `0.467`):

| Quintile (`p0_exp_loss` within band) | Q1 (Calmest) | Q2 | Q3 | Q4 | Q5 (Sharpest for mover) |
|---|---|---|---|---|---|
| Mean SF win% before move | 50.2% | 50.2% | 50.3% | 49.5% | 49.8% |
| Mean `elo_diff` (mover − opp) | +0.3 | +0.5 | -7.4 | -7.9 | -4.7 |
| Mover blunder rate (this move) | 2.3% | 4.4% | 12.8% | 23.1% | 55.3% |
| Mover final game score | **0.539** | **0.465** | **0.486** | **0.432** | **0.413** |

## 4. Figures

![Blunder rate by indicator decile](deciles.png)

![Calibration, asymmetry, and AUC ranking](calibration_and_asymmetry.png)

## 5. Concrete equal-eval examples (mover rated 1600–1999, SF win% 45–55%)

**Razor's edge (highest `blunder_mass`)**

| Game / ply | FEN | SF win% | Margin5 | Maia P(best) | Blunder P | Exp. loss | Played | Loss |
|---|---|---|---|---|---|---|---|---|
| `1WeuqEXw` p92 | `8/8/8/8/r3kp2/7R/3K4/8 w - - 4 47` | 50% | 4 | 0.04 | 91% | 31.7% | `d2c3` | 47.4% |
| `5wUcdH0I` p51 | `8/k1p4p/pp6/3P4/1nP3Q1/5N1P/q3r1P1/5RK1 b - - 1 26` | 52% | 2 | 0.03 | 94% | 37.7% | `b4d3` | 43.4% |
| `pyRqfxay` p21 | `r3kb1r/ppp2ppp/2n1p3/3P3q/2P3b1/4PN2/P3BPPP/R1BQ1RK1 b kq - 0 11` | 55% | 1 | 0.03 | 97% | 24.1% | `f8d6` | 0.0% |
| `wVEJ7ufv` p48 | `7k/1p1b2p1/7p/p1bN4/P1Bpq3/7P/1P4P1/5Q1K w - - 0 25` | 48% | 1 | 0.01 | 99% | 36.0% | `b2b3` | 31.1% |

**Quiet equality (lowest `blunder_mass`)**

| Game / ply | FEN | SF win% | Margin5 | Maia P(best) | Blunder P | Exp. loss | Played | Loss |
|---|---|---|---|---|---|---|---|---|
| `cIEpbPSd` p15 | `r1bq1rk1/pp1n1ppp/2pbpn2/3p4/2PP4/1P3NP1/P1QNPPBP/R1B1K2R b KQ - 0 8` | 49% | 8 | 0.17 | 0% | 1.6% | `d8e7` | 0.6% |
| `fCCJ2Q0w` p13 | `r1bqkbnr/3p1ppp/p1n1p3/1p2P3/2p5/2P2N2/PPBP1PPP/RNBQK2R b KQkq - 1 7` | 54% | 6 | 0.15 | 0% | 4.1% | `d8c7` | 0.0% |
| `MGm3wxBx` p51 | `5n2/1p2r3/1pnk1p1p/3p2p1/3P1p1P/2P2P2/PP2NBP1/R4K2 b - - 3 26` | 52% | 8 | 0.23 | 0% | 2.6% | `f8g6` | 3.6% |
| `XXM5VA8z` p13 | `r1bqkb1r/pp3ppp/2n1pn2/3p2B1/3P4/3B1N1P/PPP2PP1/RN1QK2R b KQkq - 1 7` | 51% | 8 | 0.08 | 0% | 3.0% | `f8e7` | 3.6% |
