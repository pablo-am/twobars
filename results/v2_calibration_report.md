# Stage 2 Publication-Grade Calibration & Benchmark Report (Maia-3)

- **Dataset:** `7,314` active unique-player positions (`1` position/player, `0` overlap with Phase 0 / Check 2).
- **Strict Player-Disjoint Split:** `4,786` Train (5-fold CV for model selection) vs. **`2,036` Untouched Held-Out Test** (evaluated once with 1,000-bootstrap 95% CIs) + `492` dedicated early-opening (`ply 0–11`) validation positions.
- **Ground Truth:** Independent Lichess server `[%eval]` win-chance drop `≥ 10%` (strictly decoupled from local Stockfish `300k` features).

## 1. Train 5-Fold CV Model Selection & Ablations

| Model Variant | 5-Fold Train AUC | Train Brier | Train Log-Loss | Train ECE |
| :--- | :---: | :---: | :---: | :---: |
| **Maia-3 `23M` (8-ply hist, positional)** | **0.8519** | **0.1089** | **0.3445** | **0.0143** |
| Maia-3 `5M` (8-ply hist, positional) | 0.8452 | 0.1113 | 0.3510 | 0.0140 |
| Maia-3 `23M` + WDL/Ponder heads | 0.8518 | 0.1089 | 0.3446 | 0.0151 |
| Maia-3 `23M` + Clock/Increment | 0.8519 | 0.1089 | 0.3445 | 0.0131 |

## 2. Strictly Untouched Held-Out Test Results (`n = 2,036` Unique Players)

| Model | Top-1 Move % | Test ROC-AUC (95% CI) | Test Brier (95% CI) | Test ECE (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| Raw Maia-3 `23M` (uncalibrated) | `55.30%` | `0.8628` (`0.8422–0.8811`) | `0.1056` (`0.0969–0.1142`) | `0.0253` (`0.0215–0.0436`) |
| **Calibrated Maia-3 `23M` (8-ply)** | **`55.30%`** | **`0.8708`** (`0.8518–0.8878`) | **`0.1019`** (`0.0942–0.1096`) | **`0.0256`** (`0.0201–0.0406`) |
| Calibrated Maia-3 `5M` (8-ply) | `53.73%` | `0.8645` (`0.8460–0.8826`) | `0.1036` (`0.0954–0.1117`) | `0.0185` (`0.0144–0.0351`) |

## 3. Held-Out Breakdown by Elo Tier (All 7 Tiers)

| Elo Tier | n (Test) | Top-1 % | Obs Blunder % | Raw Pred % | **Cal Pred %** | **Cal Bias (±95% CI)** | Test AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<1100` | 319 | 48.3% | 26.6% | 28.6% | **27.7%** | **+1.1 pp** (±4.9) | `0.8590` |
| `1100-1399` | 350 | 54.3% | 21.7% | 23.2% | **22.4%** | **+0.7 pp** (±4.3) | `0.8650` |
| `1400-1699` | 392 | 55.1% | 18.9% | 20.7% | **19.8%** | **+0.9 pp** (±3.9) | `0.8321` |
| `1700-1999` | 388 | 56.4% | 16.0% | 17.3% | **16.6%** | **+0.6 pp** (±3.6) | `0.8952` |
| `2000-2199` | 317 | 57.4% | 12.3% | 14.7% | **14.0%** | **+1.7 pp** (±3.6) | `0.9005` |
| `2200-2399` | 190 | 59.5% | 12.6% | 15.3% | **12.6%** | **-0.0 pp** (±4.7) | `0.8431` |
| `2400+` | 80 | 65.0% | 3.8% | 9.5% | **7.0%** | **+3.3 pp** (±4.2) | `0.7965` |

## 4. Held-Out Breakdown by Eval Regime (All 5 Regimes: `-5.95` to `+8.00`)

| Eval Regime | n (Test) | Obs Blunder % | Raw Pred % | **Cal Pred %** | **Cal Bias (±95% CI)** | Test AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `desperate` | 214 | 8.9% | 11.5% | **12.6%** | **+3.7 pp** (±3.8) | `0.8769` |
| `defending` | 422 | 27.7% | 28.6% | **27.5%** | **-0.2 pp** (±4.3) | `0.8066` |
| `equal` | 597 | 11.1% | 13.6% | **14.2%** | **+3.1 pp** (±2.5) | `0.9357` |
| `advantage` | 470 | 24.5% | 24.3% | **22.6%** | **-1.8 pp** (±3.9) | `0.8318` |
| `big_winning` | 333 | 13.8% | 19.0% | **14.7%** | **+0.8 pp** (±3.7) | `0.8637` |

## 5. Held-Out Breakdown by Time Control & Clock Pressure

| Slice | n (Test) | Top-1 % | Obs Blunder % | Cal Pred % | Bias (pp) | Test AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TC: `blitz` | 1188 | 56.0% | 17.7% | 18.3% | +0.6 pp | `0.8857` |
| TC: `rapid` | 703 | 54.8% | 18.8% | 19.5% | +0.7 pp | `0.8542` |
| TC: `classical` | 145 | 52.4% | 14.5% | 19.4% | +5.0 pp | `0.8287` |
| Clock `<10s` | 53 | 64.2% | 9.4% | 15.6% | +6.1 pp | `0.9792` |
| Clock `10–20s` | 69 | 60.9% | 20.3% | 17.6% | -2.7 pp | `0.8013` |
| Clock `20–60s` | 97 | 56.7% | 14.4% | 16.9% | +2.4 pp | `0.8451` |
| Clock `≥60s` | 1817 | 54.8% | 18.2% | 19.0% | +0.9 pp | `0.8737` |

## 6. Early-Opening Validation (`ply 0–11`, Untouched Cohort — No Opening Book)

| Opening Window | n | Top-1 % | Obs Blunder % | Cal Pred % | Bias (pp) | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ply 0–5` (moves 1–3) | 245 | 53.5% | 1.6% | 3.5% | +1.9 pp | `0.9367` |
| `ply 6–11` (moves 4–6) | 247 | 53.0% | 10.5% | 9.7% | -0.9 pp | `0.8947` |
| All `ply 0–11` | 492 | 53.3% | 6.1% | 6.6% | +0.5 pp | `0.9234` |

## 7. Final Deployment Weights (Fit on 100% of Main Dataset)

```json
{
  "intercept": -2.54924,
  "weights": {
    "logit_bm": 0.43859,
    "log1p_el": 0.845219,
    "elo_scaled": -0.025801,
    "elo_hi": -0.407099,
    "wp_win": -0.564292,
    "wp_win_mid": 0.329656,
    "wp_def": 0.085561,
    "wp_def_mid": 0.17818,
    "is_blitz": 0.104919,
    "is_classical": 0.063765
  }
}
```
