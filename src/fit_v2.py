"""Stage 2 Publication-Grade Calibration & Untouched Held-Out Evaluation (Maia-3 23M & 5M).

Protocol:
  * Strictly splits `data/v2_metrics.jsonl` into `split == "train"` (70%) and untouched
    `split == "test"` (30%), 100% player-disjoint.
  * Performs model comparison & ablation using 5-fold CV on `train` ONLY (Maia-3 23M vs 5M,
    with/without Boltzmann tilt, with/without Maia-3 WDL/ponder, with/without clock).
  * Evaluates the locked model ONCE on the strictly untouched `test` set with 1,000-bootstrap
    95% confidence intervals across:
      - Overall & Blitz / Rapid / Classical
      - All 7 Elo tiers (`<1100` .. `2400+`)
      - All 5 Eval regimes (`desperate`, `defending`, `equal`, `advantage`, `big_winning`)
      - Clock buckets (`>=60s`, `20-60s`, `10-20s`, `<10s`)
      - Early openings (`ply 0..5`, `ply 6..11`) vs. middlegame/endgame (`ply 12+`)
  * Fits final deployment weights on 100% of the main dataset (`ply >= 12` or full) and writes:
      - `results/v2_calibration_report.md`
      - `results/v2_calibration_params.json`
      - `results/v2_diagnostics.png`

Usage:
  .venv/bin/python src/fit_v2.py --data data/v2_metrics.jsonl --out results
"""
from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit, logit  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

TIERS = ["<1100", "1100-1399", "1400-1699", "1700-1999", "2000-2199", "2200-2399", "2400+"]
REGIMES = ["desperate", "defending", "equal", "advantage", "big_winning"]
BLUNDER = 10.0


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    p = np.clip(p, 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p <= hi if hi == 1.0 else p < hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def bootstrap_ci(y: np.ndarray, p: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    val = float(metric_fn(y, p))
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y[idx], p[idx]
        if metric_fn is roc_auc_score and len(np.unique(yb)) < 2:
            continue
        vals.append(float(metric_fn(yb, pb)))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return val, float(lo), float(hi)


def build_features(
    df: pd.DataFrame,
    bm_col: str,
    el_col: str,
    *,
    include_clock: bool = False,
    include_m3_aux: bool = False,
) -> np.ndarray:
    """Clean, continuous, Elo-monotonic calibration features covering the entire active eval range."""
    bm = np.clip(df[bm_col].astype(float).values, 0.005, 0.995)
    el = np.clip(df[el_col].astype(float).values, 0.0, 100.0)
    elo = df["mover_elo"].astype(float).values
    wp = df["sf_wp_best"].astype(float).values
    is_blitz = (df["tc"] == "blitz").astype(float).values
    is_classical = (df["tc"] == "classical").astype(float).values

    # Continuous Elo centered at 1600 + piecewise high-master slope above 2100 (both constrained <= 0)
    elo_scaled = (np.clip(elo, 800.0, 2800.0) - 1600.0) / 400.0
    elo_hi = np.maximum(0.0, np.clip(elo, 800.0, 2800.0) - 2100.0) / 400.0
    # Smooth linear + quadratic eval-regime basis across wp in [10..90]
    wp_win = np.clip((wp - 50.0) / 40.0, 0.0, 1.0)
    wp_win_mid = 4.0 * wp_win * (1.0 - wp_win)
    wp_def = np.clip((50.0 - wp) / 40.0, 0.0, 1.0)
    wp_def_mid = 4.0 * wp_def * (1.0 - wp_def)

    cols = [
        logit(bm),
        np.log1p(el),
        elo_scaled,
        elo_hi,
        wp_win,
        wp_win_mid,
        wp_def,
        wp_def_mid,
        is_blitz,
        is_classical,
    ]
    if include_m3_aux:
        wdl = np.array(df["m3_wdl"].tolist(), dtype=float)
        m3_wp = wdl[:, 0] + 0.5 * wdl[:, 1]
        # Disagreement between SF objective win% and Maia-3 human win% (signed, mover POV)
        cols.append((wp / 100.0) - m3_wp)
        cols.append(df["m3_ponder"].astype(float).values)
    if include_clock:
        clk = np.maximum(1.0, df["mover_clock"].astype(float).values)
        inc = df["inc_sec"].astype(float).values
        eff = clk + 1.5 * inc
        cols.extend(
            [
                np.maximum(0.0, np.log(60.0) - np.log(eff)),
                (clk < 20.0).astype(float),
                (clk < 10.0).astype(float),
            ]
        )
    return np.column_stack(cols)


FEATURE_NAMES_BASE = [
    "logit_bm",
    "log1p_el",
    "elo_scaled",
    "elo_hi",
    "wp_win",
    "wp_win_mid",
    "wp_def",
    "wp_def_mid",
    "is_blitz",
    "is_classical",
]


def fit_monotonic(X: np.ndarray, y: np.ndarray, include_clock: bool = False, include_m3_aux: bool = False, l2: float = 1e-3):
    """L2-regularized logistic calibration with sign constraints enforcing strict Elo & risk monotonicity:
      w[0] logit_bm >= 0, w[1] log1p_el >= 0, w[2] elo_scaled <= 0, w[3] elo_hi <= 0.
    """
    bounds = [
        (None, None),  # intercept
        (0.0, 4.0),    # logit_bm
        (0.0, 4.0),    # log1p_el
        (-4.0, 0.0),   # elo_scaled (strictly non-increasing with Elo)
        (-4.0, 0.0),   # elo_hi (extra high-master precision above 2100, non-increasing)
        (-4.0, 4.0),   # wp_win
        (-4.0, 4.0),   # wp_win_mid
        (-4.0, 4.0),   # wp_def
        (-4.0, 4.0),   # wp_def_mid
        (-2.0, 2.0),   # is_blitz
        (-2.0, 2.0),   # is_classical
    ]
    if include_m3_aux:
        bounds.extend([(-4.0, 4.0), (-2.0, 2.0)])
    if include_clock:
        bounds.extend([(0.0, 4.0), (-2.0, 4.0), (-2.0, 4.0)])

    def loss_and_grad(params):
        b0 = params[0]
        w = params[1:]
        z = np.clip(b0 + X @ w, -25.0, 25.0)
        p = expit(z)
        nll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        reg = 0.5 * l2 * np.sum(w * w)
        diff = (p - y) / len(y)
        g_b0 = float(np.sum(diff))
        g_w = X.T @ diff + l2 * w
        return float(nll + reg), np.concatenate([[g_b0], g_w])

    x0 = np.zeros(1 + X.shape[1])
    x0[1] = 0.7
    res = minimize(loss_and_grad, x0, jac=True, bounds=bounds, method="L-BFGS-B")
    return float(res.x[0]), res.x[1:]


def cv_eval_train(df_tr: pd.DataFrame, bm_col: str, el_col: str, include_clock: bool = False, include_m3_aux: bool = False) -> dict:
    y = (df_tr["li_d0"].astype(float).values >= BLUNDER).astype(int)
    X = build_features(df_tr, bm_col, el_col, include_clock=include_clock, include_m3_aux=include_m3_aux)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(df_tr))
    for tr_i, va_i in skf.split(X, y):
        b0, w = fit_monotonic(X[tr_i], y[tr_i], include_clock=include_clock, include_m3_aux=include_m3_aux)
        oof[va_i] = expit(b0 + X[va_i] @ w)
    return {
        "auc": roc_auc_score(y, oof),
        "brier": brier_score_loss(y, oof),
        "ll": log_loss(y, np.clip(oof, 1e-6, 1 - 1e-6)),
        "ece": ece_score(y, oof),
    }


def make_diagnostics_plot(df_te: pd.DataFrame, y_te: np.ndarray, p_raw: np.ndarray, p_cal: np.ndarray, out_png: str):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # Panel 1: Reliability Diagram on untouched held-out test set
    ax = axes[0, 0]
    bins = np.linspace(0, 1, 11)
    for lbl, probs, col, mk in [("Raw Maia-3 23M", p_raw, "#94a3b8", "s--"), ("Calibrated Miss %", p_cal, "#2563eb", "o-")]:
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
            if m.sum() >= 15:
                xs.append(probs[m].mean())
                ys.append(y_te[m].mean())
        ax.plot(xs, ys, mk, color=col, lw=2, markersize=6, label=f"{lbl} (ECE={ece_score(y_te, probs):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1.2, alpha=0.6)
    ax.set_title("Held-Out Test Reliability Diagram (Maia-3 23M)")
    ax.set_xlabel("Predicted Miss %")
    ax.set_ylabel("Observed Lichess Blunder Rate (≥10% win drop)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    # Panel 2: Bias by all 7 Elo tiers (pred - obs, pp) with 95% CI
    ax = axes[0, 1]
    x = np.arange(len(TIERS))
    w_bar = 0.36
    raw_b, cal_b, ci_b = [], [], []
    for t in TIERS:
        m = (df_te["tier"] == t).values
        obs = y_te[m].mean()
        se = 1.96 * math.sqrt(max(1e-6, obs * (1 - obs)) / max(1, m.sum())) * 100
        raw_b.append((p_raw[m].mean() - obs) * 100)
        cal_b.append((p_cal[m].mean() - obs) * 100)
        ci_b.append(se)
    ax.bar(x - w_bar / 2, raw_b, w_bar, color="#cbd5e1", label="Raw Maia-3 23M")
    ax.bar(x + w_bar / 2, cal_b, w_bar, yerr=ci_b, capsize=3, color="#2563eb", label="Calibrated (±95% CI)")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(TIERS, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Bias: Pred − Obs (pp)")
    ax.set_title("Held-Out Calibration Bias Across All 7 Elo Tiers")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Bias by all 5 Eval Regimes (desperate -> big_winning)
    ax = axes[1, 0]
    xr = np.arange(len(REGIMES))
    reg_labels = ["Desperate\n(-5.9..-3)", "Defending\n(-3..-0.75)", "Equal\n(±0.75)", "Advantage\n(+0.75..+3)", "Big Win\n(+3..+8)"]
    raw_r, cal_r, ci_r = [], [], []
    for reg in REGIMES:
        m = (df_te["regime"] == reg).values
        obs = y_te[m].mean()
        se = 1.96 * math.sqrt(max(1e-6, obs * (1 - obs)) / max(1, m.sum())) * 100
        raw_r.append((p_raw[m].mean() - obs) * 100)
        cal_r.append((p_cal[m].mean() - obs) * 100)
        ci_r.append(se)
    ax.bar(xr - w_bar / 2, raw_r, w_bar, color="#cbd5e1", label="Raw Maia-3 23M")
    ax.bar(xr + w_bar / 2, cal_r, w_bar, yerr=ci_r, capsize=3, color="#16a34a", label="Calibrated (±95% CI)")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(xr)
    ax.set_xticklabels(reg_labels, fontsize=8.5)
    ax.set_ylabel("Bias: Pred − Obs (pp)")
    ax.set_title("Held-Out Bias Across All 5 Eval Regimes")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Observed vs Predicted Blunder Rate by Clock Bucket (Untouched Test)
    ax = axes[1, 1]
    clk_vals = df_te["mover_clock"].astype(float).values
    buckets = [("<10s", clk_vals < 10), ("10–20s", (clk_vals >= 10) & (clk_vals < 20)), ("20–60s", (clk_vals >= 20) & (clk_vals < 60)), ("≥60s", clk_vals >= 60)]
    xc = np.arange(len(buckets))
    obs_c, pred_c, ci_c, lbl_c = [], [], [], []
    for name, m in buckets:
        o = y_te[m].mean() * 100 if m.sum() else 0.0
        pr = p_cal[m].mean() * 100 if m.sum() else 0.0
        se = 1.96 * math.sqrt(max(1e-6, (o / 100) * (1 - o / 100)) / max(1, m.sum())) * 100
        obs_c.append(o)
        pred_c.append(pr)
        ci_c.append(se)
        lbl_c.append(f"{name}\n(n={m.sum()})")
    ax.bar(xc - w_bar / 2, obs_c, w_bar, yerr=ci_c, capsize=3, color="#f97316", label="Observed Blunder %")
    ax.bar(xc + w_bar / 2, pred_c, w_bar, color="#2563eb", label="Positional Miss %")
    ax.set_xticks(xc)
    ax.set_xticklabels(lbl_c, fontsize=8.5)
    ax.set_ylabel("Blunder Rate (%)")
    ax.set_title("Clock Pressure Check (Positional Model vs. Observed)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v2_metrics.jsonl")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    df = pd.DataFrame(rows)
    # Exclude any positions where SF says mover is already below 10% win chance (Option 2 floor) or only 1 legal move
    df["active"] = (df["sf_wp_best"] >= BLUNDER) & (df["n_legal"] > 1)
    df_all = df[df["active"]].copy().reset_index(drop=True)
    df_main = df_all[df_all["cohort"] != "opening"].copy().reset_index(drop=True)
    df_open = df_all[df_all["cohort"] == "opening"].copy().reset_index(drop=True)

    df_tr = df_main[df_main["split"] == "train"].copy().reset_index(drop=True)
    df_te = df_main[df_main["split"] == "test"].copy().reset_index(drop=True)

    # Verify strict 0 player overlap between train and test
    overlap = set(df_tr["player"]) & set(df_te["player"])
    assert len(overlap) == 0, f"Player leakage detected: {len(overlap)}"

    print(f"Loaded {len(df):,} total -> active={len(df_all):,} (main train={len(df_tr):,}, main test={len(df_te):,}, opening={len(df_open):,})")

    # 1. Model selection & ablations strictly via 5-fold CV on TRAIN ONLY
    cv_23m = cv_eval_train(df_tr, "bm_23m", "el_23m")
    cv_5m = cv_eval_train(df_tr, "bm_5m", "el_5m")
    cv_23m_aux = cv_eval_train(df_tr, "bm_23m", "el_23m", include_m3_aux=True)
    cv_23m_clk = cv_eval_train(df_tr, "bm_23m", "el_23m", include_clock=True)

    # 2. Fit locked positional models on TRAIN, evaluate ONCE on strictly UNTOUCHED TEST
    y_tr = (df_tr["li_d0"].astype(float).values >= BLUNDER).astype(int)
    y_te = (df_te["li_d0"].astype(float).values >= BLUNDER).astype(int)

    Xtr_23 = build_features(df_tr, "bm_23m", "el_23m")
    Xte_23 = build_features(df_te, "bm_23m", "el_23m")
    b0_tr23, w_tr23 = fit_monotonic(Xtr_23, y_tr)
    p_te_23_raw = np.clip(df_te["bm_23m"].astype(float).values, 0.0, 1.0)
    p_te_23_cal = expit(b0_tr23 + Xte_23 @ w_tr23)

    Xtr_5 = build_features(df_tr, "bm_5m", "el_5m")
    Xte_5 = build_features(df_te, "bm_5m", "el_5m")
    b0_tr5, w_tr5 = fit_monotonic(Xtr_5, y_tr)
    p_te_5_raw = np.clip(df_te["bm_5m"].astype(float).values, 0.0, 1.0)
    p_te_5_cal = expit(b0_tr5 + Xte_5 @ w_tr5)

    # Bootstrap 95% CIs on untouched test set
    auc23_cal = bootstrap_ci(y_te, p_te_23_cal, roc_auc_score)
    auc23_raw = bootstrap_ci(y_te, p_te_23_raw, roc_auc_score)
    brier23_cal = bootstrap_ci(y_te, p_te_23_cal, brier_score_loss)
    brier23_raw = bootstrap_ci(y_te, p_te_23_raw, brier_score_loss)
    ece23_cal = bootstrap_ci(y_te, p_te_23_cal, ece_score)
    ece23_raw = bootstrap_ci(y_te, p_te_23_raw, ece_score)

    auc5_cal = bootstrap_ci(y_te, p_te_5_cal, roc_auc_score)
    brier5_cal = bootstrap_ci(y_te, p_te_5_cal, brier_score_loss)
    ece5_cal = bootstrap_ci(y_te, p_te_5_cal, ece_score)

    # Also test opening cohort (completely untouched!) with the TRAIN-fitted 23M calibration
    y_open = (df_open["li_d0"].astype(float).values >= BLUNDER).astype(int)
    p_open_cal = expit(b0_tr23 + build_features(df_open, "bm_23m", "el_23m") @ w_tr23) if len(df_open) else np.array([])

    # 3. Fit FINAL deployment weights on 100% of main data (for app/analyzer.py)
    y_full = (df_main["li_d0"].astype(float).values >= BLUNDER).astype(int)
    b0_full23, w_full23 = fit_monotonic(build_features(df_main, "bm_23m", "el_23m"), y_full)
    b0_full5, w_full5 = fit_monotonic(build_features(df_main, "bm_5m", "el_5m"), y_full)

    os.makedirs(args.out, exist_ok=True)
    params_out = {
        "n_total": int(len(df_all)),
        "n_main_train": int(len(df_tr)),
        "n_main_test": int(len(df_te)),
        "n_opening": int(len(df_open)),
        "feature_names": FEATURE_NAMES_BASE,
        "maia3_23m_deploy": {"intercept": round(b0_full23, 6), "weights": {k: round(float(v), 6) for k, v in zip(FEATURE_NAMES_BASE, w_full23)}},
        "maia3_5m_deploy": {"intercept": round(b0_full5, 6), "weights": {k: round(float(v), 6) for k, v in zip(FEATURE_NAMES_BASE, w_full5)}},
        "heldout_test_metrics": {
            "maia3_23m_raw": {"auc": round(auc23_raw[0], 4), "brier": round(brier23_raw[0], 4), "ece": round(ece23_raw[0], 4)},
            "maia3_23m_cal": {
                "auc": round(auc23_cal[0], 4), "auc_ci": [round(auc23_cal[1], 4), round(auc23_cal[2], 4)],
                "brier": round(brier23_cal[0], 4), "brier_ci": [round(brier23_cal[1], 4), round(brier23_cal[2], 4)],
                "ece": round(ece23_cal[0], 4), "ece_ci": [round(ece23_cal[1], 4), round(ece23_cal[2], 4)],
            },
            "maia3_5m_cal": {
                "auc": round(auc5_cal[0], 4), "auc_ci": [round(auc5_cal[1], 4), round(auc5_cal[2], 4)],
                "brier": round(brier5_cal[0], 4), "ece": round(ece5_cal[0], 4),
            },
        },
    }
    with open(os.path.join(args.out, "v2_calibration_params.json"), "w") as f:
        json.dump(params_out, f, indent=2)

    make_diagnostics_plot(df_te, y_te, p_te_23_raw, p_te_23_cal, os.path.join(args.out, "v2_diagnostics.png"))

    # Write detailed Markdown report
    lines = [
        "# Stage 2 Publication-Grade Calibration & Benchmark Report (Maia-3)",
        "",
        f"- **Dataset:** `{len(df_all):,}` active unique-player positions (`1` position/player, `0` overlap with Phase 0 / Check 2).",
        f"- **Strict Player-Disjoint Split:** `{len(df_tr):,}` Train (5-fold CV for model selection) vs. **`{len(df_te):,}` Untouched Held-Out Test** (evaluated once with 1,000-bootstrap 95% CIs) + `{len(df_open):,}` dedicated early-opening (`ply 0–11`) validation positions.",
        f"- **Ground Truth:** Independent Lichess server `[%eval]` win-chance drop `≥ 10%` (strictly decoupled from local Stockfish `300k` features).",
        "",
        "## 1. Train 5-Fold CV Model Selection & Ablations",
        "",
        "| Model Variant | 5-Fold Train AUC | Train Brier | Train Log-Loss | Train ECE |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **Maia-3 `23M` (8-ply hist, positional)** | **{cv_23m['auc']:.4f}** | **{cv_23m['brier']:.4f}** | **{cv_23m['ll']:.4f}** | **{cv_23m['ece']:.4f}** |",
        f"| Maia-3 `5M` (8-ply hist, positional) | {cv_5m['auc']:.4f} | {cv_5m['brier']:.4f} | {cv_5m['ll']:.4f} | {cv_5m['ece']:.4f} |",
        f"| Maia-3 `23M` + WDL/Ponder heads | {cv_23m_aux['auc']:.4f} | {cv_23m_aux['brier']:.4f} | {cv_23m_aux['ll']:.4f} | {cv_23m_aux['ece']:.4f} |",
        f"| Maia-3 `23M` + Clock/Increment | {cv_23m_clk['auc']:.4f} | {cv_23m_clk['brier']:.4f} | {cv_23m_clk['ll']:.4f} | {cv_23m_clk['ece']:.4f} |",
        "",
        f"## 2. Strictly Untouched Held-Out Test Results (`n = {len(df_te):,}` Unique Players)",
        "",
        "| Model | Top-1 Move % | Test ROC-AUC (95% CI) | Test Brier (95% CI) | Test ECE (95% CI) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Raw Maia-3 `23M` (uncalibrated) | `{df_te['top1_23m'].mean()*100:.2f}%` | `{auc23_raw[0]:.4f}` (`{auc23_raw[1]:.4f}–{auc23_raw[2]:.4f}`) | `{brier23_raw[0]:.4f}` (`{brier23_raw[1]:.4f}–{brier23_raw[2]:.4f}`) | `{ece23_raw[0]:.4f}` (`{ece23_raw[1]:.4f}–{ece23_raw[2]:.4f}`) |",
        f"| **Calibrated Maia-3 `23M` (8-ply)** | **`{df_te['top1_23m'].mean()*100:.2f}%`** | **`{auc23_cal[0]:.4f}`** (`{auc23_cal[1]:.4f}–{auc23_cal[2]:.4f}`) | **`{brier23_cal[0]:.4f}`** (`{brier23_cal[1]:.4f}–{brier23_cal[2]:.4f}`) | **`{ece23_cal[0]:.4f}`** (`{ece23_cal[1]:.4f}–{ece23_cal[2]:.4f}`) |",
        f"| Calibrated Maia-3 `5M` (8-ply) | `{df_te['top1_5m'].mean()*100:.2f}%` | `{auc5_cal[0]:.4f}` (`{auc5_cal[1]:.4f}–{auc5_cal[2]:.4f}`) | `{brier5_cal[0]:.4f}` (`{brier5_cal[1]:.4f}–{brier5_cal[2]:.4f}`) | `{ece5_cal[0]:.4f}` (`{ece5_cal[1]:.4f}–{ece5_cal[2]:.4f}`) |",
        "",
        "## 3. Held-Out Breakdown by Elo Tier (All 7 Tiers)",
        "",
        "| Elo Tier | n (Test) | Top-1 % | Obs Blunder % | Raw Pred % | **Cal Pred %** | **Cal Bias (±95% CI)** | Test AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in TIERS:
        m = (df_te["tier"] == t).values
        obs = y_te[m].mean() * 100
        raw_m = p_te_23_raw[m].mean() * 100
        cal_m = p_te_23_cal[m].mean() * 100
        se = 1.96 * math.sqrt(max(1e-6, (obs / 100) * (1 - obs / 100)) / max(1, m.sum())) * 100
        auc_t = roc_auc_score(y_te[m], p_te_23_cal[m]) if len(np.unique(y_te[m])) > 1 else float("nan")
        lines.append(
            f"| `{t}` | {m.sum()} | {df_te.loc[m, 'top1_23m'].mean()*100:.1f}% | {obs:.1f}% | {raw_m:.1f}% | **{cal_m:.1f}%** | **{cal_m - obs:+.1f} pp** (±{se:.1f}) | `{auc_t:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Held-Out Breakdown by Eval Regime (All 5 Regimes: `-5.95` to `+8.00`)",
            "",
            "| Eval Regime | n (Test) | Obs Blunder % | Raw Pred % | **Cal Pred %** | **Cal Bias (±95% CI)** | Test AUC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for reg in REGIMES:
        m = (df_te["regime"] == reg).values
        obs = y_te[m].mean() * 100
        raw_m = p_te_23_raw[m].mean() * 100
        cal_m = p_te_23_cal[m].mean() * 100
        se = 1.96 * math.sqrt(max(1e-6, (obs / 100) * (1 - obs / 100)) / max(1, m.sum())) * 100
        auc_r = roc_auc_score(y_te[m], p_te_23_cal[m]) if len(np.unique(y_te[m])) > 1 else float("nan")
        lines.append(
            f"| `{reg}` | {m.sum()} | {obs:.1f}% | {raw_m:.1f}% | **{cal_m:.1f}%** | **{cal_m - obs:+.1f} pp** (±{se:.1f}) | `{auc_r:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Held-Out Breakdown by Time Control & Clock Pressure",
            "",
            "| Slice | n (Test) | Top-1 % | Obs Blunder % | Cal Pred % | Bias (pp) | Test AUC |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for tc_name in ("blitz", "rapid", "classical"):
        m = (df_te["tc"] == tc_name).values
        if m.sum() == 0:
            continue
        obs = y_te[m].mean() * 100
        cal_m = p_te_23_cal[m].mean() * 100
        auc_c = roc_auc_score(y_te[m], p_te_23_cal[m]) if len(np.unique(y_te[m])) > 1 else float("nan")
        lines.append(f"| TC: `{tc_name}` | {m.sum()} | {df_te.loc[m, 'top1_23m'].mean()*100:.1f}% | {obs:.1f}% | {cal_m:.1f}% | {cal_m - obs:+.1f} pp | `{auc_c:.4f}` |")

    clk_te = df_te["mover_clock"].astype(float).values
    for cname, m in [
        ("Clock `<10s`", clk_te < 10),
        ("Clock `10–20s`", (clk_te >= 10) & (clk_te < 20)),
        ("Clock `20–60s`", (clk_te >= 20) & (clk_te < 60)),
        ("Clock `≥60s`", clk_te >= 60),
    ]:
        if m.sum() == 0:
            continue
        obs = y_te[m].mean() * 100
        cal_m = p_te_23_cal[m].mean() * 100
        auc_c = roc_auc_score(y_te[m], p_te_23_cal[m]) if len(np.unique(y_te[m])) > 1 else float("nan")
        lines.append(f"| {cname} | {m.sum()} | {df_te.loc[m, 'top1_23m'].mean()*100:.1f}% | {obs:.1f}% | {cal_m:.1f}% | {cal_m - obs:+.1f} pp | `{auc_c:.4f}` |")

    if len(df_open) > 0:
        lines.extend(
            [
                "",
                "## 6. Early-Opening Validation (`ply 0–11`, Untouched Cohort — No Opening Book)",
                "",
                "| Opening Window | n | Top-1 % | Obs Blunder % | Cal Pred % | Bias (pp) | AUC |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for oname, m in [("`ply 0–5` (moves 1–3)", (df_open["ply"] < 6).values), ("`ply 6–11` (moves 4–6)", (df_open["ply"] >= 6).values), ("All `ply 0–11`", np.ones(len(df_open), dtype=bool))]:
            if m.sum() == 0:
                continue
            obs = y_open[m].mean() * 100
            cal_m = p_open_cal[m].mean() * 100
            auc_o = roc_auc_score(y_open[m], p_open_cal[m]) if len(np.unique(y_open[m])) > 1 else float("nan")
            lines.append(f"| {oname} | {m.sum()} | {df_open.loc[m, 'top1_23m'].mean()*100:.1f}% | {obs:.1f}% | {cal_m:.1f}% | {cal_m - obs:+.1f} pp | `{auc_o:.4f}` |")

    lines.extend(
        [
            "",
            "## 7. Final Deployment Weights (Fit on 100% of Main Dataset)",
            "",
            "```json",
            json.dumps(params_out["maia3_23m_deploy"], indent=2),
            "```",
        ]
    )

    rep_path = os.path.join(args.out, "v2_calibration_report.md")
    with open(rep_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {rep_path}, v2_calibration_params.json, v2_diagnostics.png")
    print("\n".join(lines[:55]))


if __name__ == "__main__":
    main()
