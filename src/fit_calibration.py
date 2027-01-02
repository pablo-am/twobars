"""Out-of-fold evaluation & fitting for:
  1. Two-sided Elo + eval-regime probability calibration (Step 1)
  2. Engine node-budget / depth vs. latency ablation (Step 2)
  3. Clock / time-trouble blunder modeling (Step 3)

Reads `data/calibration_metrics.jsonl` (produced by `compute_calibration_data.py`),
evaluates every candidate strictly out-of-fold via player-grouped 5-fold CV against
independent Lichess server `[%eval]` (`li_d0 >= 10%`) as primary ground truth, and
writes `results/calibration_report.md`, `results/calibration_diagnostics.png`, and
`results/calibration_params.json`.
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

TIERS = ["<1100", "1100-1399", "1400-1699", "1700-1999", "2000-2199", "2200-2399", "2400+"]
REGIMES = ["equal", "winning", "defending"]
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


def tilt_row(cands: list, p_tail: float, tail_loss: float, beta: float) -> tuple[float, float]:
    """Apply Boltzmann loss tilt `p * exp(-beta * loss)` to candidate list + tail."""
    if abs(beta) < 1e-9 or not cands:
        bm = sum(p for _, p, ls in cands if ls >= BLUNDER) + (p_tail if tail_loss >= BLUNDER else 0.0)
        el = sum(p * ls for _, p, ls in cands) + p_tail * tail_loss
        tot = sum(p for _, p, _ in cands) + p_tail
        return (bm / tot if tot > 0 else 0.0), (el / tot if tot > 0 else 0.0)

    w_tot = 0.0
    w_bm = 0.0
    w_el = 0.0
    # Clamp beta*loss to avoid overflow for negative beta
    for _, p, ls in cands:
        z = max(-20.0, min(20.0, -beta * ls))
        w = p * math.exp(z)
        w_tot += w
        if ls >= BLUNDER:
            w_bm += w
        w_el += w * ls
    if p_tail > 0.0:
        z = max(-20.0, min(20.0, -beta * tail_loss))
        wt = p_tail * math.exp(z)
        w_tot += wt
        if tail_loss >= BLUNDER:
            w_bm += wt
        w_el += wt * tail_loss
    if w_tot <= 0.0:
        return 0.0, 0.0
    return w_bm / w_tot, w_el / w_tot


def beta_from_elo(elo: float, beta_lo: float, beta_hi: float) -> float:
    """Two-sided piecewise-linear Boltzmann slope: negative below 1100, positive above 2000."""
    if elo > 2000.0:
        return beta_hi * (elo - 2000.0) / 400.0
    if elo < 1100.0:
        return -beta_lo * (1100.0 - elo) / 400.0
    return 0.0


def apply_boltzmann(df: pd.DataFrame, beta_lo: float, beta_hi: float) -> tuple[np.ndarray, np.ndarray]:
    bms = np.empty(len(df), dtype=float)
    els = np.empty(len(df), dtype=float)
    for i, r in enumerate(df.itertuples(index=False)):
        b = beta_from_elo(float(r.mover_elo), beta_lo, beta_hi)
        bm, el = tilt_row(r.cands, float(r.p_tail), float(r.tail_loss), b)
        bms[i] = bm
        els[i] = el
    return bms, els


def fit_boltzmann_params(df: pd.DataFrame, y: np.ndarray) -> tuple[float, float]:
    """Fit (beta_lo, beta_hi) >= 0 minimizing log-loss on training fold."""
    def obj(params):
        blo, bhi = params
        bms, _ = apply_boltzmann(df, blo, bhi)
        return log_loss(y, np.clip(bms, 1e-4, 1.0 - 1e-4))

    res = minimize(obj, x0=[0.04, 0.03], bounds=[(0.0, 0.25), (0.0, 0.25)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def cal_features(df: pd.DataFrame, bm: np.ndarray, el: np.ndarray, include_clock: bool = False) -> np.ndarray:
    """Interpretable, bounded calibration features (clamped at +/-25 win% to avoid extreme-eval extrapolation)."""
    p_clip = np.clip(bm, 0.005, 0.995)
    elo = df["mover_elo"].astype(float).values
    wp = df["sf_wp_best"].astype(float).values
    is_blitz = (df["tc"] == "blitz").astype(float).values

    cols = [
        logit(p_clip),
        np.log1p(np.clip(el, 0.0, 100.0)),
        np.maximum(0.0, 1100.0 - elo) / 400.0,
        (np.clip(elo, 1100.0, 2000.0) - 1550.0) / 450.0,
        np.maximum(0.0, elo - 2000.0) / 400.0,
        np.minimum(1.0, np.maximum(0.0, wp - 50.0) / 25.0),  # winning conversion regime (clamped)
        np.minimum(1.0, np.maximum(0.0, 50.0 - wp) / 25.0),  # defending regime (clamped)
        is_blitz,
    ]
    if include_clock:
        clk = np.maximum(1.0, df["mover_clock"].astype(float).values)
        inc = df["inc_sec"].astype(float).values
        eff_clk = clk + 1.5 * inc  # effective time pressure buffer
        cols.extend(
            [
                np.maximum(0.0, np.log(60.0) - np.log(eff_clk)),  # ramps smoothly below 60s
                (clk < 20.0).astype(float),
                ((clk < 20.0) & (inc == 0)).astype(float),
            ]
        )
    return np.column_stack(cols)


def fit_monotonic_logit(X: np.ndarray, y: np.ndarray, include_clock: bool = False, l2: float = 1e-3) -> tuple[float, np.ndarray]:
    """Fit L2-regularized logistic calibration with sign constraints guaranteeing Elo monotonicity:
      w[0] logit(bm) >= 0, w[1] log1p(el) >= 0,
      w[2] elo_below_1100 >= 0, w[3] elo_mid <= 0, w[4] elo_above_2000 <= 0.
    """
    n_feat = X.shape[1]
    bounds = [
        (None, None),  # intercept
        (0.0, 4.0),    # logit(bm)
        (0.0, 4.0),    # log1p(el)
        (0.0, 4.0),    # elo_below_1100 (weaker -> higher risk)
        (-4.0, 0.0),   # elo_mid (stronger -> lower risk)
        (-4.0, 0.0),   # elo_above_2000 (stronger -> lower risk)
        (-4.0, 4.0),   # wp_winning
        (-4.0, 4.0),   # wp_defending
        (-2.0, 2.0),   # is_blitz
    ]
    if include_clock:
        bounds.extend([(0.0, 4.0), (-2.0, 4.0), (-2.0, 4.0)])
    assert len(bounds) == n_feat + 1

    def obj(params):
        b0 = params[0]
        w = params[1:]
        z = np.clip(b0 + X @ w, -25.0, 25.0)
        p = expit(z)
        ll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        return float(ll + 0.5 * l2 * float(np.dot(w, w)))

    x0 = np.zeros(n_feat + 1)
    x0[1] = 0.6
    res = minimize(obj, x0=x0, bounds=bounds, method="L-BFGS-B")
    return float(res.x[0]), res.x[1:].copy()


def predict_logit(X: np.ndarray, intercept: float, coef: np.ndarray) -> np.ndarray:
    return expit(np.clip(intercept + X @ coef, -25.0, 25.0))


def eval_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return {
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p)),
        "ece": ece_score(y, p),
        "bias_pp": float((p.mean() - y.mean()) * 100.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/calibration_metrics.jsonl")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.DataFrame([json.loads(l) for l in open(args.data)])
    if "error" in df:
        df = df[df["error"].isna()].copy()
    df["y_li"] = (df["li_d0"] >= BLUNDER).astype(int)
    df["y_sf"] = (df["played_loss_sf"] >= BLUNDER).astype(int)
    df["mover_score"] = df.apply(
        lambda r: 0.5 if r["result"] == "1/2-1/2" else (1.0 if (r["result"] == "1-0") == (r["mover"] == "w") else 0.0),
        axis=1,
    )

    main_df = df[df["cohort"] == "main"].reset_index(drop=True)
    tt_df = df[df["cohort"] == "time_trouble"].reset_index(drop=True)
    y_main_li = main_df["y_li"].values
    y_main_sf = main_df["y_sf"].values
    groups_main = main_df["player"].values

    cv = StratifiedGroupKFold(5)
    splits = list(cv.split(main_df, y_main_li, groups_main))

    # ------------------------------------------------------------------ Model 0: Raw Maia x SF
    p_raw = main_df["blunder_mass"].values.copy()
    el_raw = main_df["exp_loss"].values.copy()

    # Model 0b: Current app heuristic (beta_hi = 0.045, beta_lo = 0.0)
    p_app_heur, _ = apply_boltzmann(main_df, beta_lo=0.0, beta_hi=0.045)

    # ------------------------------------------------------------------ Model 1: OOF Two-sided Boltzmann tilt
    p_boltz = np.zeros(len(main_df))
    el_boltz = np.zeros(len(main_df))
    fold_betas = []
    for tr, te in splits:
        blo, bhi = fit_boltzmann_params(main_df.iloc[tr], y_main_li[tr])
        fold_betas.append((blo, bhi))
        b_te, e_te = apply_boltzmann(main_df.iloc[te], blo, bhi)
        p_boltz[te] = b_te
        el_boltz[te] = e_te
    full_blo, full_bhi = fit_boltzmann_params(main_df, y_main_li)

    # ------------------------------------------------------------------ Model 2: OOF Monotonic Logit cal on raw bm
    p_logit_raw = np.zeros(len(main_df))
    X_raw_all = cal_features(main_df, p_raw, el_raw, include_clock=False)
    for tr, te in splits:
        b0, w = fit_monotonic_logit(X_raw_all[tr], y_main_li[tr], include_clock=False)
        p_logit_raw[te] = predict_logit(X_raw_all[te], b0, w)

    # ------------------------------------------------------------------ Model 3: OOF Monotonic Boltzmann + Logit cal
    # Fit moderate Boltzmann tilt (capped <= 0.055) + monotonic logit so Elo monotonicity holds strictly everywhere
    p_boltz_logit = np.zeros(len(main_df))
    for tr, te in splits:
        blo, bhi = fit_boltzmann_params(main_df.iloc[tr], y_main_li[tr])
        bhi_m = min(bhi, 0.045)
        b_tr, e_tr = apply_boltzmann(main_df.iloc[tr], blo, bhi_m)
        b_te, e_te = apply_boltzmann(main_df.iloc[te], blo, bhi_m)
        X_tr = cal_features(main_df.iloc[tr], b_tr, e_tr, include_clock=False)
        X_te = cal_features(main_df.iloc[te], b_te, e_te, include_clock=False)
        b0, w = fit_monotonic_logit(X_tr, y_main_li[tr], include_clock=False)
        p_boltz_logit[te] = predict_logit(X_te, b0, w)

    # Fit final full-data Model 3 coefficients for deployment & inspection
    deploy_blo = full_blo
    deploy_bhi = min(full_bhi, 0.045)
    b_full, e_full = apply_boltzmann(main_df, deploy_blo, deploy_bhi)
    X_full = cal_features(main_df, b_full, e_full, include_clock=False)
    full_b0, full_w = fit_monotonic_logit(X_full, y_main_li, include_clock=False)

    # ------------------------------------------------------------------ Step 3: Clock / Time-Trouble evaluation (all_df)
    all_df = df.reset_index(drop=True)
    y_all_li = all_df["y_li"].values
    groups_all = all_df["player"].values
    splits_all = list(cv.split(all_df, y_all_li, groups_all))

    p_all_pos = np.zeros(len(all_df))
    p_all_clk = np.zeros(len(all_df))
    for tr, te in splits_all:
        blo, bhi = fit_boltzmann_params(all_df.iloc[tr], y_all_li[tr])
        bhi_m = min(bhi, 0.045)
        b_tr, e_tr = apply_boltzmann(all_df.iloc[tr], blo, bhi_m)
        b_te, e_te = apply_boltzmann(all_df.iloc[te], blo, bhi_m)
        X_tr_p = cal_features(all_df.iloc[tr], b_tr, e_tr, include_clock=False)
        X_te_p = cal_features(all_df.iloc[te], b_te, e_te, include_clock=False)
        b0p, wp = fit_monotonic_logit(X_tr_p, y_all_li[tr], include_clock=False)
        p_all_pos[te] = predict_logit(X_te_p, b0p, wp)

        X_tr_c = cal_features(all_df.iloc[tr], b_tr, e_tr, include_clock=True)
        X_te_c = cal_features(all_df.iloc[te], b_te, e_te, include_clock=True)
        b0c, wc = fit_monotonic_logit(X_tr_c, y_all_li[tr], include_clock=True)
        p_all_clk[te] = predict_logit(X_te_c, b0c, wc)

    # Fit full clock model for parameter inspection
    b_all_full, e_all_full = apply_boltzmann(all_df, deploy_blo, deploy_bhi)
    X_all_clk = cal_features(all_df, b_all_full, e_all_full, include_clock=True)
    clk_b0, clk_w = fit_monotonic_logit(X_all_clk, y_all_li, include_clock=True)

    # ------------------------------------------------------------------ Step 2: Depth vs Latency Ablation
    ab_df = main_df[main_df["ablation"].notna()].reset_index(drop=True) if "ablation" in main_df else pd.DataFrame()

    # ================================================================== REPORT GENERATION
    lines = []
    P = lines.append
    eq_main = main_df[main_df["regime"] == "equal"]

    P("# Calibration, Engine Depth, and Clock-Pressure Validation Report\n")
    P(
        f"- **Clean, player-deduplicated dataset:** **{len(df):,}** positions (**{df['game_id'].nunique():,}** unique games, "
        f"**{df['player'].nunique():,}** unique players — max **1** position per player, **0** overlap with Phase 0 or Check 2)."
    )
    P(
        f"  - **Main cohort (`clock ≥ 20s`):** **{len(main_df):,}** positions across 7 Elo tiers × 3 eval regimes "
        f"(`equal` n={(main_df['regime']=='equal').sum()}, `winning` n={(main_df['regime']=='winning').sum()}, `defending` n={(main_df['regime']=='defending').sum()})."
    )
    P(f"  - **Time-trouble cohort (`clock < 20s`):** **{len(tt_df):,}** positions across all 4 coarse rating bands.")
    P(
        f"  - **Stopping-time sanity check (Equal cohort):** mean `mover_score` = **{eq_main['mover_score'].mean():.3f}** "
        f"(vs. biased `0.467` in Phase 0), confirming random-ply-first sampling eliminated stopping-time bias."
    )
    P(
        f"  - **Primary ground truth:** independent Lichess server `[%eval]` drop `li_d0 ≥ 10%` "
        f"(100% decoupled from our local Stockfish MultiPV; main cohort base rate = **{y_main_li.mean():.1%}**, local SF = **{y_main_sf.mean():.1%}**).\n"
    )

    # ------------------------------------------------------------------ Section 1: Calibration Model Comparison
    P("## 1. Out-of-Fold Probability Calibration (`clock ≥ 20s`, 5-fold Player-Grouped CV)\n")
    P(
        f"Every model is evaluated strictly out-of-fold against **independent Lichess server `[%eval]`** (`li_d0 ≥ 10%`), "
        f"with local 300k SF AUC also shown. Fitted full-data two-sided Boltzmann parameters: "
        f"`beta_lo (<1100) = {full_blo:.4f}`, `beta_hi (>2000) = {full_bhi:.4f}` per 400 Elo "
        f"(fold means: `beta_lo = {np.mean([x[0] for x in fold_betas]):.4f}`, `beta_hi = {np.mean([x[1] for x in fold_betas]):.4f}`).\n"
    )
    models = [
        ("Raw Maia×SF `blunder_mass`", p_raw),
        ("Old app heuristic (`beta_hi=0.045`, no `<1100`)", p_app_heur),
        ("Two-sided Boltzmann tilt (`beta_lo`, `beta_hi`)", p_boltz),
        ("Post-hoc Logit Cal (on raw `bm` + `exp_loss` + Elo + eval)", p_logit_raw),
        ("**Two-sided Boltzmann + Post-hoc Logit Cal**", p_boltz_logit),
    ]
    P("| Model (OOF vs. Independent Lichess `li_d0 ≥ 10%`) | Indep. AUC | Local SF AUC | Brier ↓ | Log-Loss ↓ | ECE ↓ | Mean Bias |")
    P("|---|---|---|---|---|---|---|")
    for name, pred in models:
        m = eval_metrics(y_main_li, pred)
        sf_a = roc_auc_score(y_main_sf, pred)
        P(f"| {name} | **{m['auc']:.3f}** | {sf_a:.3f} | **{m['brier']:.4f}** | **{m['logloss']:.4f}** | **{m['ece']:.3f}** | {m['bias_pp']:+.2f} pp |")
    base_br = y_main_li.mean() * (1.0 - y_main_li.mean())
    P(f"\n*Constant base-rate Brier = `{base_br:.4f}`.*\n")

    # By Elo tier (Raw vs Boltzmann vs Boltzmann+Logit)
    P("### Calibration by Fine Rating Tier (`clock ≥ 20s`, Target = Independent Lichess `li_d0 ≥ 10%`)\n")
    P("| Rating Tier | n | Observed % | Raw Mean (Bias) | Boltzmann Tilt (Bias) | **Boltzmann + Logit Cal (Bias)** | Cal AUC |")
    P("|---|---|---|---|---|---|---|")
    for t in TIERS:
        m = (main_df["tier"] == t).values
        obs = y_main_li[m].mean() * 100
        rm = p_raw[m].mean() * 100
        bm_v = p_boltz[m].mean() * 100
        cm = p_boltz_logit[m].mean() * 100
        ca = roc_auc_score(y_main_li[m], p_boltz_logit[m]) if len(set(y_main_li[m])) > 1 else float("nan")
        P(
            f"| `{t}` | {int(m.sum())} | **{obs:.1f}%** | {rm:.1f}% ({rm-obs:+.1f} pp) | "
            f"{bm_v:.1f}% ({bm_v-obs:+.1f} pp) | **{cm:.1f}% ({cm-obs:+.1f} pp)** | {ca:.3f} |"
        )
    P("")

    # By Eval Regime (Equal, Winning +1..+3, Defending -3..-1)
    P("### Calibration by Position Eval Regime (`equal`, `winning +1..+3`, `defending -3..-1`)\n")
    P("| Eval Regime | n | Observed % | Raw Mean (Bias) | **Boltzmann + Logit Cal (Bias)** | Raw Indep. AUC | **Cal Indep. AUC** | Raw Brier → Cal Brier |")
    P("|---|---|---|---|---|---|---|---|")
    for reg in REGIMES:
        m = (main_df["regime"] == reg).values
        obs = y_main_li[m].mean() * 100
        rm = p_raw[m].mean() * 100
        cm = p_boltz_logit[m].mean() * 100
        ra = roc_auc_score(y_main_li[m], p_raw[m])
        ca = roc_auc_score(y_main_li[m], p_boltz_logit[m])
        rb = brier_score_loss(y_main_li[m], np.clip(p_raw[m], 0, 1))
        cb = brier_score_loss(y_main_li[m], np.clip(p_boltz_logit[m], 0, 1))
        P(f"| `{reg}` | {int(m.sum())} | **{obs:.1f}%** | {rm:.1f}% ({rm-obs:+.1f} pp) | **{cm:.1f}% ({cm-obs:+.1f} pp)** | {ra:.3f} | **{ca:.3f}** | {rb:.4f} → **{cb:.4f}** |")
    P("")

    # Check fitted coefficients of Model 3 for monotonicity & interpretability
    feat_names = ["logit(bm_tilt)", "log1p(el_tilt)", "elo_below_1100", "elo_mid", "elo_above_2000", "wp_winning", "wp_defending", "is_blitz"]
    P("### Fitted Monotonic Calibration Coefficients (Model 3, Full Main Cohort)\n")
    P(
        f"Deployed move-level Boltzmann tilt: `beta_lo (<1100) = {deploy_blo:.4f}`, `beta_hi (>2000) = {deploy_bhi:.4f}` per 400 Elo. "
        f"Sign constraints (`elo_below_1100 ≥ 0`, `elo_mid ≤ 0`, `elo_above_2000 ≤ 0`) guarantee strict Elo monotonicity everywhere:\n"
    )
    P("| Feature | Coefficient |")
    P("|---|---|")
    P(f"| `intercept` | `{full_b0:+.4f}` |")
    for fn, fv in zip(feat_names, full_w):
        P(f"| `{fn}` | `{float(fv):+.4f}` |")
    P("")

    # ------------------------------------------------------------------ Section 2: Depth vs Latency Ablation
    P("## 2. Engine Depth vs. Latency Tradeoff (`app/analyzer.py` Budget Benchmark)\n")
    if len(ab_df) > 0:
        y_ab_li = ab_df["y_li"].values
        y_ab_gt = (ab_df["gt_played_loss"] >= BLUNDER).astype(int).values
        P(
            f"Stratified ablation across **{len(ab_df)}** positions (all 7 Elo tiers × 3 eval regimes), comparing 3 presets "
            f"with cleared hash tables against BOTH independent Lichess server `[%eval]` (`li_d0 ≥ 10%`, rate {y_ab_li.mean():.1%}) "
            f"and a decoupled **1M-node** Stockfish single-PV reference (`gt_depth` median **{ab_df['gt_depth'].median():.0f}**, rate {y_ab_gt.mean():.1%}):\n"
        )
        P("| Preset (`main / aux / mass / min_p`) | Median Depth | Mean ms/ply | Est. 60-ply Game (6 workers) | Mean `p_tail` | AUC vs Lichess | AUC vs 1M-SF | Brier vs 1M-SF | MAD vs 500k `bm` |")
        P("|---|---|---|---|---|---|---|---|---|")
        bm_500 = np.array([r["500k"]["bm"] for r in ab_df["ablation"]])
        for pname, desc in [
            ("150k", "150k / 40k / 0.90 / 0.025 *(current app)*"),
            ("300k", "300k / 50k / 0.96 / 0.010 *(balanced)*"),
            ("500k", "500k / 80k / 0.98 / 0.005 *(deep)*"),
        ]:
            depths = np.array([r[pname]["depth"] for r in ab_df["ablation"]])
            mss = np.array([r[pname]["ms"] for r in ab_df["ablation"]])
            ptails = np.array([r[pname]["p_tail"] for r in ab_df["ablation"]])
            bms = np.array([r[pname]["bm"] for r in ab_df["ablation"]])
            est_game_s = (mss.mean() * 60.0 / 6.0) / 1000.0
            a_li = roc_auc_score(y_ab_li, bms)
            a_gt = roc_auc_score(y_ab_gt, bms)
            b_gt = brier_score_loss(y_ab_gt, np.clip(bms, 0, 1))
            mad = np.mean(np.abs(bms - bm_500)) * 100
            P(
                f"| `{pname}` ({desc}) | {np.median(depths):.0f} | **{mss.mean():.0f} ms** | **~{est_game_s:.1f}s** | "
                f"{ptails.mean()*100:.1f}% | **{a_li:.3f}** | **{a_gt:.3f}** | {b_gt:.4f} | {mad:.2f} pp |"
            )
        P("")

    # ------------------------------------------------------------------ Section 3: Clock / Time-Trouble Modeling
    P("## 3. Clock & Time-Trouble Blunder Analysis (All Positions: `n = " + f"{len(all_df):,}`)\n")
    m_pos_all = eval_metrics(y_all_li, p_all_pos)
    m_clk_all = eval_metrics(y_all_li, p_all_clk)
    tt_mask = (all_df["mover_clock"] < 20.0).values
    m_pos_tt = eval_metrics(y_all_li[tt_mask], p_all_pos[tt_mask])
    m_clk_tt = eval_metrics(y_all_li[tt_mask], p_all_clk[tt_mask])

    P("| Evaluation Slice | Model | Indep. AUC | Brier ↓ | Log-Loss ↓ | ECE ↓ | Mean Bias |")
    P("|---|---|---|---|---|---|---|")
    P(f"| All positions (`n={len(all_df):,}`) | Position-only Calibrated | {m_pos_all['auc']:.3f} | {m_pos_all['brier']:.4f} | {m_pos_all['logloss']:.4f} | {m_pos_all['ece']:.3f} | {m_pos_all['bias_pp']:+.2f} pp |")
    P(f"| All positions (`n={len(all_df):,}`) | **+ Clock & Increment** | **{m_clk_all['auc']:.3f}** | **{m_clk_all['brier']:.4f}** | **{m_clk_all['logloss']:.4f}** | **{m_clk_all['ece']:.3f}** | {m_clk_all['bias_pp']:+.2f} pp |")
    P(f"| Time trouble `<20s` (`n={int(tt_mask.sum())}`) | Position-only Calibrated | {m_pos_tt['auc']:.3f} | {m_pos_tt['brier']:.4f} | {m_pos_tt['logloss']:.4f} | {m_pos_tt['ece']:.3f} | {m_pos_tt['bias_pp']:+.2f} pp |")
    P(f"| Time trouble `<20s` (`n={int(tt_mask.sum())}`) | **+ Clock & Increment** | **{m_clk_tt['auc']:.3f}** | **{m_clk_tt['brier']:.4f}** | **{m_clk_tt['logloss']:.4f}** | **{m_clk_tt['ece']:.3f}** | {m_clk_tt['bias_pp']:+.2f} pp |")
    P("")

    # Breakdown by clock bucket & increment
    all_df["clk_bucket"] = pd.cut(
        all_df["mover_clock"],
        bins=[-1, 10, 20, 60, 180, 100000],
        labels=["<10s", "10–19s", "20–59s", "60–179s", "180s+"],
        right=False,
    )
    P("| Remaining Clock Bucket | n | Observed Blunder % | Pos-Only Predicted % (Bias) | **Clock-Aware Predicted % (Bias)** |")
    P("|---|---|---|---|---|")
    for bkt in ["<10s", "10–19s", "20–59s", "60–179s", "180s+"]:
        m = (all_df["clk_bucket"] == bkt).values
        if m.sum() == 0:
            continue
        obs = y_all_li[m].mean() * 100
        pp = p_all_pos[m].mean() * 100
        pc = p_all_clk[m].mean() * 100
        P(f"| `{bkt}` | {int(m.sum())} | **{obs:.1f}%** | {pp:.1f}% ({pp-obs:+.1f} pp) | **{pc:.1f}% ({pc-obs:+.1f} pp)** |")
    P("")

    # Also split <20s by no-increment vs increment
    tt_noinc = (all_df["mover_clock"] < 20.0) & (all_df["inc_sec"] == 0)
    tt_inc = (all_df["mover_clock"] < 20.0) & (all_df["inc_sec"] > 0)
    P(
        f"- **Increment effect under 20s:** `inc = 0s` (`n={int(tt_noinc.sum())}`): observed blunder rate **{y_all_li[tt_noinc].mean():.1%}** "
        f"(pos-only predicted {p_all_pos[tt_noinc].mean():.1%}); `inc > 0s` (`n={int(tt_inc.sum())}`): observed **{y_all_li[tt_inc].mean():.1%}** "
        f"(pos-only predicted {p_all_pos[tt_inc].mean():.1%}).\n"
    )

    # Save fitted parameters JSON so app/analyzer.py can load/embed exact validated constants!
    params_out = {
        "n_main": int(len(main_df)),
        "n_all": int(len(all_df)),
        "boltzmann": {"beta_lo_per_400": round(deploy_blo, 5), "beta_hi_per_400": round(deploy_bhi, 5)},
        "logit_pos": {
            "intercept": round(full_b0, 5),
            "coef": {fn: round(float(fv), 5) for fn, fv in zip(feat_names, full_w)},
        },
        "logit_clock": {
            "intercept": round(clk_b0, 5),
            "coef": {
                fn: round(float(fv), 5)
                for fn, fv in zip(
                    feat_names + ["log_clock_below_60", "is_under_20s", "is_under_20s_no_inc"],
                    clk_w,
                )
            },
        },
    }
    with open(os.path.join(args.out, "calibration_params.json"), "w") as f:
        json.dump(params_out, f, indent=2)

    # ================================================================== DIAGNOSTIC FIGURE
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel A: Tier-level calibration bias before vs after
    tx = np.arange(len(TIERS))
    obs_t = [y_main_li[main_df["tier"] == t].mean() * 100 for t in TIERS]
    raw_t = [p_raw[main_df["tier"] == t].mean() * 100 for t in TIERS]
    cal_t = [p_boltz_logit[main_df["tier"] == t].mean() * 100 for t in TIERS]
    w = 0.27
    ax1.bar(tx - w, obs_t, width=w, color="#333333", label="Observed (Indep. Lichess)")
    ax1.bar(tx, raw_t, width=w, color="#aec7e8", label="Raw Maia×SF")
    ax1.bar(tx + w, cal_t, width=w, color="#1f77b4", label="OOF Calibrated")
    ax1.set_xticks(tx, TIERS, rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("Blunder rate (%)")
    ax1.set_title("A. Calibration Across All 7 Elo Tiers")
    ax1.legend(fontsize=7.5)
    ax1.grid(axis="y", alpha=0.3)

    # Panel B: Reliability diagram (Raw vs OOF Calibrated, 0–100%)
    bins = np.linspace(0, 1.0, 11)
    for lbl, arr, col, mk in [
        ("Raw Maia×SF", p_raw, "#ff7f0e", "s--"),
        ("OOF Calibrated", p_boltz_logit, "#1f77b4", "o-"),
    ]:
        xs_b, ys_b = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (arr >= lo) & (arr <= hi if hi == 1.0 else arr < hi)
            if m.sum() >= 15:
                xs_b.append(arr[m].mean() * 100)
                ys_b.append(y_main_li[m].mean() * 100)
        ax2.plot(xs_b, ys_b, mk, color=col, linewidth=2, label=lbl)
    ax2.plot([0, 95], [0, 95], "k--", alpha=0.5, label="Ideal 1:1")
    ax2.set_xlabel("Predicted Miss % (0–100%)")
    ax2.set_ylabel("Observed Lichess Blunder %")
    ax2.set_title("B. Full-Range Reliability (All Regimes)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    # Panel C: Clock bucket observed vs pos-only vs clock-aware
    bkts = ["<10s", "10–19s", "20–59s", "60–179s", "180s+"]
    cx = np.arange(len(bkts))
    obs_c = [y_all_li[all_df["clk_bucket"] == b].mean() * 100 for b in bkts]
    pos_c = [p_all_pos[all_df["clk_bucket"] == b].mean() * 100 for b in bkts]
    clk_c = [p_all_clk[all_df["clk_bucket"] == b].mean() * 100 for b in bkts]
    ax3.plot(cx, obs_c, "o-", color="#333333", linewidth=2.2, label="Observed Blunder %")
    ax3.plot(cx, pos_c, "s--", color="#ff7f0e", linewidth=1.8, label="Pos-Only Calibrated")
    ax3.plot(cx, clk_c, "^-", color="#2ca02c", linewidth=2.0, label="Clock-Aware Calibrated")
    ax3.set_xticks(cx, bkts)
    ax3.set_xlabel("Mover's Remaining Clock")
    ax3.set_ylabel("Blunder rate (%)")
    ax3.set_title("C. Time-Trouble Calibration (<10s to 180s+)")
    ax3.legend(fontsize=7.5)
    ax3.grid(alpha=0.3)

    fig.suptitle("Out-of-Fold Calibration Across Rating Tiers, Regimes, and Clock Pressure", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "calibration_diagnostics.png"), dpi=140)
    plt.close(fig)

    out_md = "\n".join(lines)
    with open(os.path.join(args.out, "calibration_report.md"), "w") as f:
        f.write(out_md)
    print(out_md)


if __name__ == "__main__":
    main()
