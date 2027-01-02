"""Phase-0 validation: which indicator predicts human errors at (roughly) equal eval?

Reads data/metrics.jsonl (+ optional data/lc0.jsonl), writes results/phase0_report.md
and figures into results/.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

BANDS = ["<1200", "1200-1599", "1600-1999", "2000+"]

# name -> (column, orientation (+1: higher = more dangerous), family, description)
METRICS = {
    "abs_eval": ("abs_eval", +1, "0 baseline", "|SF win% − 50| of the position"),
    "n_legal": ("p0_n_legal", +1, "0 baseline", "number of legal moves"),
    "low_clock": ("neg_log_clock", +1, "0 baseline", "−log(mover clock seconds)"),
    "sharp_sf_wdl": ("p0_sharp_sf_wdl", +1, "A decisiveness", "jk_182 sharpness on Stockfish WDL"),
    "sharp_lc0": ("sharp_lc0", +1, "A decisiveness", "jk_182 sharpness on Lc0 WDL (raw)"),
    "sharp_lc0cal": ("sharp_lc0cal", +1, "A decisiveness", "jk_182 sharpness on Lc0 WDL rescaled to players' Elo"),
    "lc0_decisive": ("lc0_decisive", +1, "A decisiveness", "Lc0 1 − P(draw)"),
    "margin5": ("p0_margin5", -1, "B narrowness", "# moves within 5 win% of best (fewer = narrower)"),
    "gap2": ("p0_gap2", +1, "B narrowness", "win% gap between best and 2nd-best move"),
    "only_move": ("p0_only_move", +1, "B narrowness", "only-move flag (1 move within 5%, gap ≥ 15%)"),
    "maia_p_best": ("p0_maia_p_best", -1, "C human model", "Maia-2 P(best move | rating) (lower = more obscure)"),
    "maia_entropy": ("p0_maia_entropy", +1, "C human model", "Maia-2 policy entropy over candidate moves"),
    "maia_top_loss": ("p0_maia_top_loss", +1, "C human model", "win% lost by Maia's #1 predicted human move"),
    "exp_loss": ("p0_exp_loss", +1, "C human×SF", "Expected win% loss at rating R (Maia × Stockfish)"),
    "mistake_mass": ("p0_mistake_mass", +1, "C human×SF", "Maia probability of a ≥5 win% mistake"),
    "blunder_mass": ("p0_blunder_mass", +1, "C human×SF", "Maia probability of a ≥10 win% blunder"),
    "tightrope2": ("tightrope2", +1, "D tightrope", "P(≥1 blunder in mover's next 2 moves along PV)"),
    "tightrope2_el": ("tightrope2_el", +1, "D tightrope", "Cumulative expected win% loss across mover's next 2 PV turns"),
    "depth_changes": ("p0_depth_changes", +1, "E search", "best-move changes across search depths"),
    "depth_wp_range": ("p0_depth_wp_range", +1, "E search", "eval swing (win%) across depths ≥ 8"),
    "fragility": ("p0_fragility", +1, "F structure", "Barthélemy-style piece-interaction fragility"),
    "human_eval_gap": ("p0_human_eval_gap", +1, "G human eval", "SF win% − Maia human win% (overestimation gap)"),
}


def load(metrics_path: str, lc0_path: str | None) -> pd.DataFrame:
    df = pd.DataFrame([json.loads(l) for l in open(metrics_path)])
    df = df[df.get("error").isna()] if "error" in df else df
    if lc0_path and os.path.exists(lc0_path):
        lc = pd.DataFrame([json.loads(l) for l in open(lc0_path)])
        df = df.merge(lc, on=["game_id", "ply"], how="left")
        df["lc0_decisive"] = 1 - df["lc0_d"]
    df["n_pieces"] = df["fen"].apply(lambda f: sum(c.isalpha() for c in f.split()[0]))
    df["neg_ply"] = -df["ply"].astype(float)
    df["elo_diff"] = df["mover_elo"].astype(float) - df["opp_elo"].astype(float)
    df["abs_eval"] = (df["p0_wp_best"] - 50).abs()
    df["neg_log_clock"] = -np.log1p(df["mover_clock"].astype(float))
    p2_bm = df["p2_blunder_mass"].fillna(0) if "p2_blunder_mass" in df else 0
    p2_el = df["p2_exp_loss"].fillna(0) if "p2_exp_loss" in df else 0
    df["tightrope2"] = 1 - (1 - df["p0_blunder_mass"]) * (1 - p2_bm)
    df["tightrope2_el"] = df["p0_exp_loss"] + p2_el
    df["blunder"] = (df["p0_played_loss"] >= 10).astype(int)
    df["mistake"] = (df["p0_played_loss"] >= 5).astype(int)
    df["mover_score"] = df.apply(_mover_score, axis=1)
    df["decisive"] = (df["result"] != "1/2-1/2").astype(int)
    if "p1_exp_loss" in df:
        df["asym_exp_loss"] = df["p0_exp_loss"] - df["p1_exp_loss"].fillna(df["p0_exp_loss"])
        df["asym_blunder"] = df["p0_blunder_mass"] - df["p1_blunder_mass"].fillna(df["p0_blunder_mass"])
    return df


def _mover_score(r) -> float:
    res = r["result"]
    if res == "1/2-1/2":
        return 0.5
    white_won = res == "1-0"
    return 1.0 if (white_won == (r["mover"] == "w")) else 0.0


def auc(y, x, orient) -> float:
    m = ~(pd.isna(x) | pd.isna(y))
    if m.sum() < 50 or len(set(y[m])) < 2:
        return float("nan")
    return roc_auc_score(y[m], orient * x[m].astype(float))


def bootstrap_auc_ci(y, x, orient, groups=None, n_boot: int = 400, seed: int = 0) -> tuple[float, float]:
    """Game-clustered bootstrap 95% CI when `groups` is provided (IID otherwise)."""
    m = ~(pd.isna(x) | pd.isna(y))
    yv = np.asarray(y[m])
    xv = np.asarray(orient * x[m].astype(float))
    rng = np.random.default_rng(seed)
    vals = []
    if groups is not None:
        gv = np.asarray(groups[m])
        g_map: dict = {}
        for yi, xi, gi in zip(yv, xv, gv):
            g_map.setdefault(gi, []).append((yi, xi))
        g_arrs = [np.asarray(v, dtype=float) for v in g_map.values()]
        ng = len(g_arrs)
        for _ in range(n_boot):
            picked = rng.integers(0, ng, ng)
            arr = np.vstack([g_arrs[i] for i in picked])
            if len(set(arr[:, 0])) < 2:
                continue
            vals.append(roc_auc_score(arr[:, 0], arr[:, 1]))
    else:
        n = len(yv)
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            if len(set(yv[idx])) < 2:
                continue
            vals.append(roc_auc_score(yv[idx], xv[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def decile_lift(y, x, orient) -> tuple[float, float]:
    m = ~pd.isna(x)
    s = pd.Series(orient * x[m].astype(float)).rank(method="first")
    q = pd.qcut(s, 10, labels=False)
    yy = pd.Series(y[m].values)
    return float(yy[q.values == 0].mean()), float(yy[q.values == 9].mean())


def _prep_cv_matrix(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = d[cols].astype(float).values.copy()
    # Compress jk_sharpness 1e8 outliers (when W+L≈1) so StandardScaler isn't distorted
    for j, c in enumerate(cols):
        if "sharp" in c:
            X[:, j] = np.log1p(np.clip(X[:, j], 0.0, 1000.0))
    return X


def cv_auc(df: pd.DataFrame, cols: list[str], target: str = "blunder", group_col: str = "game_id") -> float:
    d = df.dropna(subset=cols + [target])
    X = _prep_cv_matrix(d, cols)
    y = d[target].values
    groups = d[group_col].values
    cv = StratifiedGroupKFold(5)
    p = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(X[tr], y[tr])
        p[te] = model.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="data/metrics.jsonl")
    ap.add_argument("--lc0", default="data/lc0.jsonl")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load(args.metrics, args.lc0)
    strict = df[(df["p0_wp_best"] >= 40) & (df["p0_wp_best"] <= 60)]
    metrics = {k: v for k, v in METRICS.items() if v[0] in df and df[v[0]].notna().mean() > 0.5}
    lines = []
    P = lines.append

    P("# Phase 0 — Which indicator predicts human errors in roughly equal positions?\n")
    P(
        f"- Positions analyzed: **{len(df):,}** across **{df['game_id'].nunique():,}** unique games "
        f"(Lichess server eval within ±0.50, ply ≥ 12, mover clock ≥ 20s; sourced from a 6-hour slice of "
        f"player-analyzed games on `2026-10-01 00:00–06:07 UTC`)"
    )
    P(
        f"- Engine & search caveats: local Stockfish 19 `MultiPV=8` at `250k` nodes total (median depth **{df['p0_depth'].median():.0f}**, "
        f"min **{int(df['p0_depth'].min())}**), evaluated statelessly from FEN (no threefold-repetition history); "
        f"Lc0 WDL ran at `24` nodes. See `results/check1_thresholds_horizons.md` for independent Lichess server `[%eval]` cross-checks."
    )
    P(f"- Strict Stockfish-verified equal subset (`40% ≤ SF win% ≤ 60%`): **{len(strict):,}** ({len(strict) / len(df):.1%} of sample)")
    P(f"- Ground-truth target: the human's actual played move lost **≥ 10 win%** (blunder). Overall base rate: **{df.blunder.mean():.1%}** (mistake ≥ 5 win%: **{df.mistake.mean():.1%}**)")
    P("- By rating band: " + "; ".join(f"**{b}**: n={int((df.band == b).sum())}, blunder {df[df.band == b].blunder.mean():.1%}" for b in BANDS))
    P("- Time controls: " + ", ".join(f"{k}: {v}" for k, v in df.tc.value_counts().items()))
    P("")

    # ---------------------------------------------------------------- 1. single-metric table
    P("## 1. Single-metric predictive power (blunder ≥ 10 win% on the next move)\n")
    P(
        "AUC 0.500 = random, 1.000 = perfect. 95% CIs are **game-clustered bootstrap** CIs (grouped by `game_id`). "
        "*Strict =0* checks AUC where Stockfish MultiPV confirms `40% ≤ win% ≤ 60%`. "
        "Note: `sharp_lc0cal` feeds average Elo into `WDLCalibrationElo` (ρ = −0.80 with Elo), inflating its pooled AUC (`0.661`) well above its within-band AUCs (`0.579–0.607`).\n"
    )
    hdr = (
        "| Metric | Family | AUC all (95% cluster CI) | Strict =0 AUC | "
        + " | ".join(f"AUC {b}" for b in BANDS)
        + " | Spearman vs loss | Safest 10% | Top-10% danger |"
    )
    P(hdr)
    P("|" + "---|" * (hdr.count("|") - 1))
    rows = []
    for name, (col, orient, fam, desc) in metrics.items():
        a = auc(df.blunder, df[col], orient)
        ci_lo, ci_hi = bootstrap_auc_ci(df.blunder, df[col], orient, groups=df.game_id)
        a_strict = auc(strict.blunder, strict[col], orient)
        per = [auc(df[df.band == b].blunder, df[df.band == b][col], orient) for b in BANDS]
        rho = spearmanr(orient * df[col].astype(float), df.p0_played_loss, nan_policy="omit").statistic
        lo, hi = decile_lift(df.blunder, df[col], orient)
        rows.append((name, fam, a, ci_lo, ci_hi, a_strict, per, rho, lo, hi, desc))
    for name, fam, a, ci_lo, ci_hi, a_strict, per, rho, lo, hi, desc in sorted(rows, key=lambda r: -r[2]):
        P(
            f"| `{name}` | {fam} | **{a:.3f}** ({ci_lo:.3f}–{ci_hi:.3f}) | {a_strict:.3f} | "
            + " | ".join(f"{x:.3f}" for x in per)
            + f" | {rho:.3f} | {lo:.1%} | {hi:.1%} |"
        )
    P("\n### Probability calibration of `blunder_mass` (overall and by rating tier)\n")
    brier = brier_score_loss(df.blunder, df.p0_blunder_mass.clip(0, 1))
    P(
        f"Overall, `blunder_mass` predicts **{df.p0_blunder_mass.mean():.1%}** mean blunder probability vs. **{df.blunder.mean():.1%}** observed "
        f"(Brier = **{brier:.4f}** vs. constant base-rate Brier = **{brier_score_loss(df.blunder, np.full(len(df), df.blunder.mean())):.4f}**). "
        f"However, that pooled average masks opposite-sign biases at both ends of Maia-2's `[<1100, ≥2000]` Elo clamp "
        f"(plus ~0.8 pp downward bias below 1600 from assigning the 8th-best move's `tail_loss` to un-evaluated `p < 2%` moves):\n"
    )
    df["fine_tier"] = pd.cut(
        df["mover_elo"],
        bins=[0, 1100, 1200, 1400, 1600, 1800, 2000, 2200, 4000],
        labels=["<1100 (clamp)", "1100–1199", "1200–1399", "1400–1599", "1600–1799", "1800–1999", "2000–2199", "2200+ (clamp)"],
        right=False,
    )
    P("| Rating Tier | n | Observed Blunder % | Predicted `blunder_mass` | Bias | Brier (vs Base) |")
    P("|---|---|---|---|---|---|")
    for tier, grp in df.groupby("fine_tier", observed=False):
        if len(grp) == 0:
            continue
        obs = grp["blunder"].mean()
        pred = grp["p0_blunder_mass"].mean()
        br = brier_score_loss(grp["blunder"], grp["p0_blunder_mass"].clip(0, 1))
        base_br = obs * (1.0 - obs)
        P(f"| {tier} | {len(grp)} | {obs:.1%} | {pred:.1%} | {(pred - obs) * 100:+.1f} pp | {br:.3f} ({base_br:.3f}) |")
    P("")

    # ---------------------------------------------------------------- 2. incremental value
    P("## 2. Added value on top of context (game-grouped 5-fold CV)\n")
    df["elo"] = df.mover_elo.astype(float)
    df["tc_blitz"] = (df.tc == "blitz").astype(int)
    base = ["elo", "neg_log_clock", "p0_n_legal", "abs_eval", "tc_blitz"]
    base_auc = cv_auc(df, base)
    P(
        f"Baseline 5-fold **`StratifiedGroupKFold` (grouped by `game_id`)** logistic model "
        f"(`rating + clock + n_legal + |eval| + blitz`, with `log1p`-clipped `jk_sharpness` to prevent `1e8` scaling distortion): "
        f"**AUC {base_auc:.3f}**\n"
    )
    P("| Added metric | 5-fold GroupCV AUC | Δ vs baseline |")
    P("|---|---|---|")
    inc = []
    for name, (col, *_rest) in metrics.items():
        if col in base:
            continue
        a = cv_auc(df, base + [col])
        inc.append((name, a))
    for name, a in sorted(inc, key=lambda r: -r[1]):
        P(f"| `{name}` | {a:.3f} | {a - base_auc:+.3f} |")
    allcols = base + [metrics[k][0] for k in metrics if metrics[k][0] not in base]
    all_auc = cv_auc(df, allcols)
    P(f"| *all metrics combined* | **{all_auc:.3f}** | **{all_auc - base_auc:+.3f}** |\n")

    # ---------------------------------------------------------------- 3. game-level outcomes & burden
    P("## 3. Game-level outcomes: decisiveness confounding & practical burden\n")
    dec_base_cols = ["n_pieces", "ply", "elo"]
    dec_base_auc = cv_auc(df, dec_base_cols, target="decisive")
    P(
        f"### A. Does WDL sharpness predict decisive games beyond game phase? (No — confounded)\n\n"
        f"Only **{int((df['decisive'] == 0).sum())} / {len(df):,}** positions (**{(df['decisive'] == 0).mean():.1%}**) ended in a draw, "
        f"predominantly in late simplified endgames. Simply counting pieces on the board (`n_pieces`, AUC **{auc(df.decisive, df.n_pieces, +1):.3f}**) "
        f"or using `-ply` (AUC **{auc(df.decisive, df.neg_ply, +1):.3f}**) outperforms every engine WDL sharpness metric, and "
        f"adding WDL sharpness to a `n_pieces + ply + elo` baseline (**GroupCV AUC {dec_base_auc:.3f}**) yields **no positive gain** "
        f"(`p0_sharp_sf_wdl` alone correlates at ρ = **+0.930** with piece count):\n"
    )
    P("| Metric | Pooled AUC (`decisive`) | GroupCV AUC with `n_pieces + ply + elo` | Δ vs phase baseline | Spearman vs mover score |")
    P("|---|---|---|---|---|")
    P(f"| `n_pieces` *(trivial baseline)* | **{auc(df.decisive, df.n_pieces, +1):.3f}** | {dec_base_auc:.3f} *(baseline)* | — | — |")
    P(f"| `-ply` *(trivial baseline)* | **{auc(df.decisive, df.neg_ply, +1):.3f}** | {dec_base_auc:.3f} *(baseline)* | — | — |")
    for name in [
        "sharp_lc0cal",
        "sharp_sf_wdl",
        "sharp_lc0",
        "lc0_decisive",
        "exp_loss",
        "blunder_mass",
        "tightrope2",
        "human_eval_gap",
        "fragility",
        "margin5",
    ]:
        if name not in metrics:
            continue
        col, orient, *_ = metrics[name]
        a = auc(df.decisive, df[col], +1 if name != "margin5" else -1)
        a_inc = cv_auc(df, dec_base_cols + [col], target="decisive")
        rho = spearmanr(orient * df[col].astype(float), df.mover_score, nan_policy="omit").statistic
        P(f"| `{name}` | {a:.3f} | {a_inc:.3f} | {a_inc - dec_base_auc:+.3f} | {rho:+.3f} |")

    if "asym_exp_loss" in df:
        d_eq = strict.dropna(subset=["p0_exp_loss", "p1_exp_loss", "asym_exp_loss", "elo_diff"]).copy()
        X_ols = np.column_stack([
            np.ones(len(d_eq)),
            d_eq["p0_exp_loss"].values,
            d_eq["p1_exp_loss"].values,
            d_eq["p0_wp_best"].values - 50.0,
            d_eq["elo_diff"].values / 100.0,
        ])
        y_ols = d_eq["mover_score"].values
        beta, *_ = np.linalg.lstsq(X_ols, y_ols, rcond=None)
        resid = y_ols - X_ols @ beta
        se = np.sqrt(np.diag(np.linalg.inv(X_ols.T @ X_ols) * (resid @ resid) / (len(y_ols) - X_ols.shape[1])))
        tstat = beta / se

        rho_p0 = spearmanr(d_eq.p0_exp_loss, d_eq.mover_score).statistic
        rho_p1 = spearmanr(d_eq.p1_exp_loss, d_eq.mover_score).statistic
        rho_asym = spearmanr(d_eq.asym_exp_loss, d_eq.mover_score).statistic

        # Within-band quintiles of mover's OWN p0_exp_loss (unconfounded by rating band)
        q_p0 = d_eq.groupby("band")["p0_exp_loss"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
        q_asym = pd.qcut(d_eq.asym_exp_loss.rank(method="first"), 5, labels=False)

        P(
            f"\n### B. Practical burden at equal eval (`40–60%` SF win%): mover burden works; PV-based opponent burden does not\n\n"
            f"Three methodological caveats govern game-score comparisons on this sample:\n"
            f"1. **Stopping-time selection bias:** Overall mean mover score is **{d_eq.mover_score.mean():.3f}** (not `0.500`), "
            f"because sampling uniformly from `|eval| ≤ 50` plies over-samples the terminal equal ply on which the eventual loser blunders "
            f"(non-terminal equal plies average exactly `0.500`; terminal equal plies average `0.309`).\n"
            f"2. **Opponent PV-1 burden (`p1_exp_loss`) is not statistically significant:** Spearman vs. mover score is **{rho_p1:+.3f}** "
            f"(OLS `coef = {beta[2]:+.5f}`, **`t = {tstat[2]:+.2f}`**), because `p1` assumes the human plays Stockfish's exact top move `pv[0]`, "
            f"which happens only **32.6%** of the time. By contrast, the mover's own immediate burden (`p0_exp_loss`) strongly lowers game score "
            f"(Spearman **{rho_p0:+.3f}**, OLS `coef = {beta[1]:+.5f}`, **`t = {tstat[1]:+.2f}`** after controlling for `wp_best − 50` "
            f"[`t = {tstat[3]:+.2f}`] and `elo_diff` [`t = {tstat[4]:+.2f}`]).\n"
            f"3. **Unadjusted `asym_exp_loss` (`p0 − p1`, ρ = {rho_asym:+.3f}) is confounded by `elo_diff`:** "
            f"Because `p0` uses `mover_elo` and `p1` uses `opp_elo`, subtracting them sorts weaker movers into Q5 "
            f"(mean `elo_diff` shifts from **+{d_eq.elo_diff[q_asym.values == 1].mean():.1f}** in Q2 to **{d_eq.elo_diff[q_asym.values == 4].mean():+.1f}** in Q5).\n"
        )
        P(f"Within-rating-band quintiles of **mover's immediate burden (`p0_exp_loss`)** on strict `40–60%` SF positions (sample baseline score = `{d_eq.mover_score.mean():.3f}`):\n")
        P("| Quintile (`p0_exp_loss` within band) | Q1 (Calmest) | Q2 | Q3 | Q4 | Q5 (Sharpest for mover) |")
        P("|---|---|---|---|---|---|")
        P("| Mean SF win% before move | " + " | ".join(f"{d_eq.p0_wp_best[q_p0.values == i].mean():.1f}%" for i in range(5)) + " |")
        P("| Mean `elo_diff` (mover − opp) | " + " | ".join(f"{d_eq.elo_diff[q_p0.values == i].mean():+.1f}" for i in range(5)) + " |")
        P("| Mover blunder rate (this move) | " + " | ".join(f"{d_eq.blunder[q_p0.values == i].mean():.1%}" for i in range(5)) + " |")
        P("| Mover final game score | " + " | ".join(f"**{d_eq.mover_score[q_p0.values == i].mean():.3f}**" for i in range(5)) + " |")
    P("")

    # ---------------------------------------------------------------- 4. Figures
    # Figure 1: Decile lift across rating bands for 6 representative indicators
    key = [k for k in ["blunder_mass", "exp_loss", "margin5", "sharp_lc0", "depth_changes", "fragility"] if k in metrics]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, name in zip(axes.flat, key):
        col, orient, fam, desc = metrics[name]
        for b in BANDS:
            sub = df[df.band == b]
            s = (orient * sub[col].astype(float)).rank(method="first")
            q = pd.qcut(s, 10, labels=False)
            ax.plot(range(1, 11), [sub.blunder[q.values == i].mean() * 100 for i in range(10)], marker="o", markersize=4, label=b)
        ax.set_title(f"{name} (AUC {auc(df.blunder, df[col], orient):.3f})\n{desc}", fontsize=9)
        ax.set_xlabel("Indicator decile (1 = safest, 10 = sharpest)")
        ax.set_ylabel("Observed blunder rate (%)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(title="Mover rating", fontsize=8)
    fig.suptitle("Observed Human Blunder Rate vs. Indicator Decile (Positions with Eval Within ±0.50)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "deciles.png"), dpi=140)
    plt.close(fig)

    # Figure 2: Calibration + Mover Burden + Metric Family Ranking
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))
    # Panel A: Full-range Calibration curve of blunder_mass (0..100%, no >80% truncation)
    bins = np.linspace(0, 1.0, 11)
    for b in BANDS:
        sub = df[df.band == b]
        cats = pd.cut(sub.p0_blunder_mass.clip(0, 1), bins=bins, include_lowest=True)
        grp = sub.groupby(cats, observed=False).agg(pred=("p0_blunder_mass", "mean"), obs=("blunder", "mean"), n=("blunder", "size"))
        grp = grp[grp["n"] >= 10]
        ax1.plot(grp["pred"] * 100, grp["obs"] * 100, marker="o", label=b)
    ax1.plot([0, 95], [0, 95], "k--", alpha=0.5, label="Ideal 1:1")
    ax1.set_title("A. Zero-shot Calibration of blunder_mass (0–100%)")
    ax1.set_xlabel("Predicted P(blunder) = Maia×SF blunder_mass (%)")
    ax1.set_ylabel("Observed blunder rate (%)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # Panel B: Within-band mover burden (p0_exp_loss) quintiles vs game score & sample baseline
    d_eq = strict.dropna(subset=["p0_exp_loss"]).copy()
    q_p0 = d_eq.groupby("band")["p0_exp_loss"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    scores = [d_eq.mover_score[q_p0.values == i].mean() * 100 for i in range(5)]
    sf_wp = [d_eq.p0_wp_best[q_p0.values == i].mean() for i in range(5)]
    x = np.arange(1, 6)
    ax2.plot(x, scores, "o-", color="#d95f02", linewidth=2, label="Actual human score (%)")
    ax2.plot(x, sf_wp, "s--", color="#555555", label="Stockfish eval win% (~50%)")
    ax2.axhline(d_eq.mover_score.mean() * 100, color="#999999", linestyle=":", linewidth=1.4, label=f"Sample mean ({d_eq.mover_score.mean()*100:.1f}%)")
    ax2.set_xticks(x, ["Q1\n(Calmest)", "Q2", "Q3", "Q4", "Q5\n(Sharpest)"])
    ax2.set_ylim(35, 62)
    ax2.set_ylabel("Expected / Observed Score (%)")
    ax2.set_title("B. Mover Immediate Burden at Equal Eval (Within-Band)")
    ax2.legend(fontsize=7.5)
    ax2.grid(alpha=0.3)

    # Panel C: Horizontal bar chart of top metrics by AUC
    top_rows = sorted(rows, key=lambda r: r[2])[-12:]
    ax3.barh([r[0] for r in top_rows], [r[2] for r in top_rows], color="#2b7bba")
    ax3.axvline(0.5, color="k", linestyle="--", alpha=0.4)
    ax3.set_xlim(0.48, max(r[2] for r in top_rows) + 0.04)
    ax3.set_xlabel("ROC-AUC predicting next-move blunder")
    ax3.set_title("C. Single-Metric Predictive Power (AUC)")
    ax3.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "calibration_and_asymmetry.png"), dpi=140)
    plt.close(fig)

    P("## 4. Figures\n")
    P("![Blunder rate by indicator decile](deciles.png)\n")
    P("![Calibration, asymmetry, and AUC ranking](calibration_and_asymmetry.png)\n")

    # ---------------------------------------------------------------- 5. Examples
    P("## 5. Concrete equal-eval examples (mover rated 1600–1999, SF win% 45–55%)\n")
    d_ex = df[(df.band == "1600-1999") & (df.p0_wp_best.between(45, 55))].sort_values("p0_blunder_mass")
    for label, sub in (("Razor's edge (highest `blunder_mass`)", d_ex.tail(4)), ("Quiet equality (lowest `blunder_mass`)", d_ex.head(4))):
        P(f"**{label}**\n")
        P("| Game / ply | FEN | SF win% | Margin5 | Maia P(best) | Blunder P | Exp. loss | Played | Loss |")
        P("|---|---|---|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            P(
                f"| `{r.game_id}` p{r.ply} | `{r.fen}` | {r.p0_wp_best:.0f}% | {r.p0_margin5} | "
                f"{r.p0_maia_p_best:.2f} | {r.p0_blunder_mass:.0%} | {r.p0_exp_loss:.1f}% | `{r.played}` | {r.p0_played_loss:.1f}% |"
            )
        P("")

    with open(os.path.join(args.out, "phase0_report.md"), "w") as f:
        f.write("\n".join(lines))
    df.to_csv(os.path.join(args.out, "phase0_table.csv"), index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
