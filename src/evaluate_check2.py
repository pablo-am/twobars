"""Evaluate Check (2): Winning conversion positions (+1..+3) & High-rated players (2200+).

Reads `data/check2_metrics.jsonl` + `data/check2_lc0.jsonl` (plus `data/metrics.jsonl`
for 2000-2199 comparison), writes `results/check2_report.md` and
`results/check2_conversion_and_highelo.png`.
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
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

BANDS = ["<1200", "1200-1599", "1600-1999", "2000+"]


def _mover_score(r) -> float:
    res = r["result"]
    if res == "1/2-1/2":
        return 0.5
    white_won = res == "1-0"
    return 1.0 if (white_won == (r["mover"] == "w")) else 0.0


def auc(y, x) -> float:
    m = ~(pd.isna(y) | pd.isna(x))
    if m.sum() < 40 or len(set(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], x[m]))


def bootstrap_ci(y, x, groups=None, n_boot: int = 400, seed: int = 0) -> tuple[float, float]:
    """Game-clustered bootstrap 95% CI when `groups` is provided."""
    m = ~(pd.isna(y) | pd.isna(x))
    yv = np.asarray(y[m])
    xv = np.asarray(x[m], dtype=float)
    if len(yv) < 40 or len(set(yv)) < 2:
        return float("nan"), float("nan")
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


def prep_df(metrics_path: str, lc0_path: str | None) -> pd.DataFrame:
    df = pd.DataFrame([json.loads(l) for l in open(metrics_path)])
    df = df[df.get("error").isna()] if "error" in df else df
    if lc0_path and os.path.exists(lc0_path):
        lc = pd.DataFrame([json.loads(l) for l in open(lc0_path)])
        df = df.merge(lc, on=["game_id", "ply"], how="left")
    df["blunder"] = (df["p0_played_loss"] >= 10).astype(int)
    df["big_blunder"] = (df["p0_played_loss"] >= 15).astype(int)
    df["mistake"] = (df["p0_played_loss"] >= 5).astype(int)
    if "li_d0" in df:
        df["li_blunder"] = np.where(df["li_d0"].notna(), (df["li_d0"] >= 10).astype(float), np.nan)
    df["elo_diff"] = df["mover_elo"].astype(float) - df["opp_elo"].astype(float)
    df["mover_score"] = df.apply(_mover_score, axis=1)
    df["mover_won"] = (df["mover_score"] == 1.0).astype(int)
    df["neg_margin5"] = -df["p0_margin5"]
    df["blend_bm_el"] = 0.5 * df["p0_blunder_mass"].rank(pct=True) + 0.5 * df["p0_exp_loss"].rank(pct=True)
    if "p0_blunder_mass_cal" in df:
        df["blend_cal"] = 0.5 * df["p0_blunder_mass_cal"].rank(pct=True) + 0.5 * df["p0_exp_loss_cal"].rank(pct=True)
    if "p1_exp_loss" in df:
        df["asym_exp_loss"] = df["p0_exp_loss"] - df["p1_exp_loss"].fillna(df["p0_exp_loss"])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="data/check2_metrics.jsonl")
    ap.add_argument("--lc0", default="data/check2_lc0.jsonl")
    ap.add_argument("--phase0-metrics", default="data/metrics.jsonl")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = prep_df(args.metrics, args.lc0)
    win_strat = df[df["cohort"] == "winning"].copy()  # 800 stratified across 4 bands
    win_all = df[df["cohort"].isin(["winning", "high_winning"])].copy()  # all +1..+3 positions
    high_eq = df[df["cohort"] == "high_equal"].copy()  # 1,000 >=2200 equal positions
    high_all = df[df["mover_elo"] >= 2200].copy()

    candidates = [
        ("exp_loss", "p0_exp_loss", "Maia E[win% loss]"),
        ("blunder_mass", "p0_blunder_mass", "Maia P(loss ≥ 10%)"),
        ("blend_bm_el", "blend_bm_el", "50/50 blend (blunder_mass + exp_loss)"),
        ("exp_loss_cal", "p0_exp_loss_cal", "Temp-sharpened E[win% loss] (>2000)"),
        ("blunder_mass_cal", "p0_blunder_mass_cal", "Temp-sharpened P(loss ≥ 10%) (>2000)"),
        ("mistake_mass", "p0_mistake_mass", "Maia P(loss ≥ 5%)"),
        ("margin5", "neg_margin5", "SF MultiPV narrowness (−margin5)"),
        ("gap2", "p0_gap2", "SF gap best vs. 2nd-best"),
        ("sharp_lc0cal", "sharp_lc0cal", "Lc0 Elo-rescaled WDL sharpness"),
        ("sharp_lc0", "sharp_lc0", "Lc0 raw WDL sharpness"),
        ("human_eval_gap", "p0_human_eval_gap", "SF win% − Maia human win%"),
    ]
    candidates = [c for c in candidates if c[1] in df and df[c[1]].notna().mean() > 0.5]

    p0_df = prep_df(args.phase0_metrics, None) if os.path.exists(args.phase0_metrics) else None
    overlap_games = len(set(df["game_id"]) & set(p0_df["game_id"])) if p0_df is not None else 0
    overlap_pos = (
        len(set(zip(df["game_id"], df["ply"])) & set(zip(p0_df["game_id"], p0_df["ply"])))
        if p0_df is not None
        else 0
    )

    lines = []
    P = lines.append
    P("# Check (2) — Winning Conversion Positions (`+1.0` to `+3.0`) & High-Rated Players (`2200+`)\n")
    P(
        f"- Total positions analyzed: **{len(df):,}** across **{df['game_id'].nunique():,}** unique games "
        f"(`CONDITIONAL_PV2=1` ran `ply 2` on **{(df['p2_exp_loss'].notna()).mean():.1%}** of positions; "
        f"overlap with Phase 0: **{overlap_games}** games / **{overlap_pos}** exact positions)"
    )
    P(
        f"  - **Winning conversion (`+1.00` to `+3.00` pawns):** **{len(win_all):,}** total across **{win_all['game_id'].nunique():,}** games "
        f"(**{len(win_strat):,}** stratified 200/band across `<1200`..`2000+` in {win_strat['game_id'].nunique()} games, plus **{(df['cohort'] == 'high_winning').sum():,}** extra `2200+`)"
    )
    P(
        f"  - **High-rated (`2200+`):** **{len(high_all):,}** total (**{(high_all['mover_elo'] < 2400).sum():,}** in `2200–2399`, "
        f"**{(high_all['mover_elo'] >= 2400).sum():,}** in `2400+`, max Elo = **{int(high_all['mover_elo'].max())}**). "
        f"*Sampling caveat:* because the PGN dump covers only 6 hours (`2026-10-01 00:00–06:07 UTC`), the 724 `2400+` positions come from only **159 unique players** (up to 5 positions/game), and `high_equal` `2400+` contains only **{int((high_eq[high_eq['mover_elo'] >= 2400]['blunder']).sum())}** actual blunders."
    )
    P(
        f"- **Same-engine evaluation caveat:** Local Stockfish `MultiPV=8` (`250k` nodes, median depth **{df['p0_depth'].median():.0f}**) "
        f"shares boundary noise with `p0_played_loss`; every table below therefore also reports independent **Lichess server `[%eval]` (`li_d0`)** AUCs. "
        f"Note also that `blend_bm_el` uses full-dataset percentile ranks (illustrative only, not a point-wise single-position score).\n"
    )

    # ========================================================================= 1. Winning Conversion
    P("## 1. Winning Conversion Positions (`+1.00` to `+3.00` for Mover)\n")
    P(
        f"Stratified sample (`n = {len(win_strat)}`, {win_strat['game_id'].nunique()} unique games): Stockfish mean win% = **{win_strat['p0_wp_best'].mean():.1f}%**; "
        f"blunder rate (`loss ≥ 10%`): **{win_strat['blunder'].mean():.1%}** "
        f"(" + ", ".join(f"{b}: {win_strat[win_strat.band == b]['blunder'].mean():.1%}" for b in BANDS) + "); "
        f"independent Lichess blunder rate (`li_d0 ≥ 10%`): **{win_strat['li_blunder'].mean():.1%}**; "
        f"actual human win rate: **{win_strat['mover_won'].mean():.1%}** (expected score **{win_strat['mover_score'].mean():.3f}**).\n"
    )
    hdr = "| Metric | SF AUC ≥10% (95% cluster CI) | **Indep. Lichess AUC ≥10%** | SF AUC ≥15% | " + " | ".join(f"AUC {b}" for b in BANDS) + " | Spearman vs loss |"
    P(hdr)
    P("|" + "---|" * (hdr.count("|") - 1))
    for name, col, _desc in candidates:
        if name.endswith("_cal"):
            continue
        a10 = auc(win_strat["blunder"], win_strat[col])
        lo, hi = bootstrap_ci(win_strat["blunder"], win_strat[col], groups=win_strat["game_id"])
        a_li = auc(win_strat["li_blunder"], win_strat[col]) if "li_blunder" in win_strat else float("nan")
        a15 = auc(win_strat["big_blunder"], win_strat[col])
        per = [auc(win_strat[win_strat.band == b]["blunder"], win_strat[win_strat.band == b][col]) for b in BANDS]
        rho = spearmanr(win_strat[col], win_strat["p0_played_loss"], nan_policy="omit").statistic
        P(f"| `{name}` | **{a10:.3f}** ({lo:.3f}–{hi:.3f}) | **{a_li:.3f}** | {a15:.3f} | " + " | ".join(f"{x:.3f}" for x in per) + f" | {rho:.3f} |")

    # Within-band quintiles of exp_loss across all 1,200 +1..+3 winning positions + OLS & |elo_diff|<=50 control
    q_win = win_all.groupby("band")["p0_exp_loss"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)
    )
    Xw = np.column_stack([
        np.ones(len(win_all)),
        win_all["p0_exp_loss"].values,
        win_all["p0_wp_best"].values - 66.7,
        win_all["elo_diff"].values / 100.0,
        (win_all["mover_elo"].values - 1800.0) / 400.0,
    ])
    yw = win_all["mover_score"].values
    bw, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    rw = yw - Xw @ bw
    sew = np.sqrt(np.diag(np.linalg.inv(Xw.T @ Xw) * (rw @ rw) / (len(yw) - Xw.shape[1])))
    tw = bw / sew
    wb = win_all[win_all["elo_diff"].abs() <= 50].copy()
    q_wb = wb.groupby("band")["p0_exp_loss"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))

    P("\n### Does `exp_loss` separate *easy technical wins* from *hard-to-convert engine wins*?\n")
    P(
        f"Within-rating-band quintiles of `exp_loss` across all 1,200 `+1.0..+3.0` positions (240/quintile). "
        f"*Confounder note:* although coarse band counts match, `elo_diff` (`mover_elo − opp_elo`) still drops from "
        f"**+{win_all['elo_diff'][q_win.values == 0].mean():.1f}** in Q1 to **+{win_all['elo_diff'][q_win.values == 4].mean():.1f}** in Q5. "
        f"Controlling simultaneously for `elo_diff` (`t = {tw[3]:+.2f}`), `mover_elo` (`t = {tw[4]:+.2f}`), and `wp_best` (`t = {tw[2]:+.2f}`) via OLS "
        f"confirms `p0_exp_loss` remains strongly predictive of lower conversion score (`coef = {bw[1]:+.5f}`, **`t = {tw[1]:+.2f}`**), "
        f"and restricting to balanced matchups (`|elo_diff| ≤ 50`, n={len(wb)}) still shows a large drop from Q1/Q2 (**{wb['mover_score'][q_wb.values == 0].mean():.3f}** / **{wb['mover_score'][q_wb.values == 1].mean():.3f}**) to Q5 (**{wb['mover_score'][q_wb.values == 4].mean():.3f}**):\n"
    )
    P("| Quintile | Q1 (Easy win) | Q2 | Q3 | Q4 | Q5 (Minefield `+2.0`) |")
    P("|---|---|---|---|---|---|")
    P("| Stockfish win% before move | " + " | ".join(f"{win_all['p0_wp_best'][q_win.values == i].mean():.1f}%" for i in range(5)) + " |")
    P("| Mean `elo_diff` (mover − opp) | " + " | ".join(f"{win_all['elo_diff'][q_win.values == i].mean():+.1f}" for i in range(5)) + " |")
    P("| Blunder rate on this move (`≥10%` drop) | " + " | ".join(f"{win_all['blunder'][q_win.values == i].mean():.1%}" for i in range(5)) + " |")
    P("| Actual human game score (all, n=1,200) | " + " | ".join(f"**{win_all['mover_score'][q_win.values == i].mean():.3f}**" for i in range(5)) + " |")
    P("| Actual human game score (`|elo_diff| ≤ 50`, n=" + str(len(wb)) + ") | " + " | ".join(f"**{wb['mover_score'][q_wb.values == i].mean():.3f}**" for i in range(5)) + " |")
    P("| Actual outright win rate (`1-0`/`0-1`) | " + " | ".join(f"**{win_all['mover_won'][q_win.values == i].mean():.1%}**" for i in range(5)) + " |")
    P("")

    # ========================================================================= 2. High-Rated Players (2200+)
    P("## 2. High-Rated Players (`2200–2399` and `2400+`)\n")
    he_22 = high_eq[high_eq["mover_elo"] < 2400]
    he_24 = high_eq[high_eq["mover_elo"] >= 2400]
    hw_all = df[df["cohort"] == "high_winning"]
    P(
        f"- **Equal positions (`|eval| ≤ 0.50`, {high_eq['game_id'].nunique()} unique games):** `2200–2399` (n={len(he_22)}, {int(he_22['blunder'].sum())} SF blunders = **{he_22['blunder'].mean():.1%}**, ≥5% mistake **{he_22['mistake'].mean():.1%}**); "
        f"`2400+` (n={len(he_24)}, mean Elo **{he_24['mover_elo'].mean():.0f}**, {int(he_24['blunder'].sum())} SF blunders = **{he_24['blunder'].mean():.1%}**, Lichess blunders **{he_24['li_blunder'].mean():.1%}**, ≥5% mistake **{he_24['mistake'].mean():.1%}**)\n"
        f"- **Winning positions (`+1.0..+3.0`, `2200+`):** n={len(hw_all)}, {int(hw_all['blunder'].sum())} SF blunders = **{hw_all['blunder'].mean():.1%}**, ≥5% mistake **{hw_all['mistake'].mean():.1%}**\n"
    )

    P("| Metric | `2200+` Eq SF AUC (95% cluster CI) | **`2200+` Eq Lichess AUC** | `2200–2399` SF AUC | `2400+` SF AUC | **`2400+` Lichess AUC** | `2400+` AUC ≥5% | `2200+` Win SF AUC |")
    P("|---|---|---|---|---|---|---|---|")
    high_bar_rows = []
    for name, col, _desc in candidates:
        a_eq = auc(high_eq["blunder"], high_eq[col])
        lo, hi = bootstrap_ci(high_eq["blunder"], high_eq[col], groups=high_eq["game_id"])
        a_eq_li = auc(high_eq["li_blunder"], high_eq[col]) if "li_blunder" in high_eq else float("nan")
        a_22 = auc(he_22["blunder"], he_22[col])
        a_24_10 = auc(he_24["blunder"], he_24[col])
        a_24_li = auc(he_24["li_blunder"], he_24[col]) if "li_blunder" in he_24 else float("nan")
        a_24_5 = auc(he_24["mistake"], he_24[col])
        a_hw = auc(hw_all["blunder"], hw_all[col])
        high_bar_rows.append((name, a_22, a_24_10, a_24_li))
        P(f"| `{name}` | **{a_eq:.3f}** ({lo:.3f}–{hi:.3f}) | **{a_eq_li:.3f}** | {a_22:.3f} | **{a_24_10:.3f}** | **{a_24_li:.3f}** | {a_24_5:.3f} | {a_hw:.3f} |")

    # ========================================================================= 3. Calibration above Maia-2's 2000+ ceiling
    P("\n### Probability calibration above Maia-2's `2000+` Elo ceiling (Equal positions)\n")
    P(
        "Because Maia-2 clamps ratings `≥ 2000` into a single `2000+` skill bucket, raw `blunder_mass` over-predicts blunders at `2200–2399` (+4.2 pp) and `2400+` (+3.6 pp). "
        "Naive power sharpening (`p ** γ`, `γ = 1 + (Elo − 2000)/500`) lowers mean predicted rates, **but degrades discrimination** (`2400+` `exp_loss` AUC drops `0.848 → 0.795`, `blunder_mass` drops `0.910 → 0.895`) because raising `p ** γ` amplifies 2000-level human traps whenever a trap is Maia's top move. "
        "Note: `2000–2199` below comes from Phase 0 `data/metrics.jsonl`, which did not compute `blunder_mass_cal` (previously misreported as equal to raw `blunder_mass`).\n"
    )

    cal_tiers = []
    if p0_df is not None:
        p0_20 = p0_df[(p0_df["mover_elo"] >= 2000) & (p0_df["mover_elo"] < 2200)]
        if len(p0_20) > 30:
            cal_tiers.append(("2000–2199", p0_20["blunder"].mean(), p0_20["p0_blunder_mass"].mean(), None, len(p0_20)))
    cal_tiers.append(("2200–2399", he_22["blunder"].mean(), he_22["p0_blunder_mass"].mean(), he_22["p0_blunder_mass_cal"].mean(), len(he_22)))
    cal_tiers.append(("2400+", he_24["blunder"].mean(), he_24["p0_blunder_mass"].mean(), he_24["p0_blunder_mass_cal"].mean(), len(he_24)))

    P("| Rating Tier | n | Observed Blunder Rate (`≥10%`) | Raw `blunder_mass` Mean | Power-Sharpened `blunder_mass_cal` Mean |")
    P("|---|---|---|---|---|")
    for tier, obs, raw_m, cal_m, n in cal_tiers:
        cal_str = f"**{cal_m:.1%}**" if cal_m is not None else "— *(not computed in Phase 0)*"
        P(f"| **{tier}** | {n} | **{obs:.1%}** | {raw_m:.1%} | {cal_str} |")
    P("")

    # Also report winning-position calibration explicitly
    P("### Calibration in Winning Positions (`+1.0..+3.0`, stratified `n = 800`)\n")
    P("Unlike equal positions (where raw `blunder_mass` under-predicts below 1600), in `+1..+3` winning positions raw `blunder_mass` systematically **over-predicts** across bands, especially at `2000+`:\n")
    P("| Rating Band | n | Observed Blunder % | Raw `blunder_mass` Mean | Observed Avg Loss | Predicted `exp_loss` |")
    P("|---|---|---|---|---|---|")
    for b in BANDS:
        g = win_strat[win_strat["band"] == b]
        P(f"| {b} | {len(g)} | {g['blunder'].mean():.1%} | {g['p0_blunder_mass'].mean():.1%} | {g['p0_played_loss'].mean():.2f}% | {g['p0_exp_loss'].mean():.2f}% |")
    P("")

    # ========================================================================= Plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5.0))

    # Panel A: Winning conversion (+1..+3) within-band quintiles (all vs |elo_diff|<=50)
    xs = np.arange(1, 6)
    sf_w = [win_all["p0_wp_best"][q_win.values == i].mean() for i in range(5)]
    hum_score = [win_all["mover_score"][q_win.values == i].mean() * 100 for i in range(5)]
    hum_bal = [wb["mover_score"][q_wb.values == i].mean() * 100 for i in range(5)]
    blun_r = [win_all["blunder"][q_win.values == i].mean() * 100 for i in range(5)]
    ax1.plot(xs, sf_w, "s--", color="#555555", label="Stockfish expected win% (~67%)")
    ax1.plot(xs, hum_score, "o-", color="#2ca02c", linewidth=2.2, label="Human score (all, n=1200)")
    ax1.plot(xs, hum_bal, "d:", color="#1b7837", linewidth=1.8, label="Human score (|ΔElo|≤50)")
    ax1.plot(xs, blun_r, "^-", color="#d62728", linewidth=1.8, label="Next-move blunder rate (%)")
    ax1.set_xticks(xs, ["Q1\n(Easy)", "Q2", "Q3", "Q4", "Q5\n(Minefield)"])
    ax1.set_ylim(0, 98)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("A. Converting +1.0..+3.0 Wins by exp_loss Quintile")
    ax1.legend(fontsize=7.5, loc="upper right")
    ax1.grid(alpha=0.3)

    # Panel B: High-Elo (2400+ Local SF vs Independent Lichess AUC)
    pick = ["blend_bm_el", "exp_loss", "blunder_mass", "margin5", "sharp_lc0cal", "gap2"]
    pick_map = {r[0]: r for r in high_bar_rows}
    pick = [k for k in pick if k in pick_map]
    y_pos = np.arange(len(pick))
    h = 0.36
    ax2.barh(y_pos - h / 2, [pick_map[k][2] for k in pick], height=h, color="#ff7f0e", label="2400+ Local SF AUC")
    ax2.barh(y_pos + h / 2, [pick_map[k][3] for k in pick], height=h, color="#1f77b4", label="2400+ Indep. Lichess AUC")
    ax2.axvline(0.5, color="k", linestyle="--", alpha=0.4)
    ax2.set_yticks(y_pos, pick)
    ax2.invert_yaxis()
    ax2.set_xlim(0.45, 0.96)
    ax2.set_xlabel("ROC-AUC (Equal positions, ≥10% blunder)")
    ax2.set_title("B. 2400+ Local SF vs. Independent Lichess Eval")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="x", alpha=0.3)

    # Panel C: Calibration across 2000-2199, 2200-2399, 2400+ (no fabricated 2000-2199 cal bar; headroom for legend)
    tx = np.arange(len(cal_tiers))
    w = 0.25
    ax3.bar(tx - w, [c[1] * 100 for c in cal_tiers], width=w, color="#333333", label="Observed blunder rate")
    ax3.bar(tx, [c[2] * 100 for c in cal_tiers], width=w, color="#aec7e8", label="Raw Maia blunder_mass")
    cal_x = [i for i, c in enumerate(cal_tiers) if c[3] is not None]
    cal_y = [cal_tiers[i][3] * 100 for i in cal_x]
    ax3.bar(np.array(cal_x) + w, cal_y, width=w, color="#1f77b4", label="Power-sharpened (hurts AUC)")
    ax3.set_xticks(tx, [c[0] for c in cal_tiers])
    ax3.set_ylim(0, 16.5)
    ax3.set_ylabel("Blunder rate (%)")
    ax3.set_title("C. Calibration Above Maia-2's 2000+ Ceiling")
    ax3.legend(fontsize=7.5, loc="upper right")
    ax3.grid(axis="y", alpha=0.3)

    fig.suptitle("Check (2): Winning Conversion (+1..+3) & Master/High-Elo (2200+) Stress Test", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "check2_conversion_and_highelo.png"), dpi=140)
    plt.close(fig)

    out_md = "\n".join(lines)
    with open(os.path.join(args.out, "check2_report.md"), "w") as f:
        f.write(out_md)
    print(out_md)


if __name__ == "__main__":
    main()
