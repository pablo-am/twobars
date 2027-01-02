"""Check (1): Multi-threshold error severity & 2-3 move actual-game horizon analysis.

Tests whether `blunder_mass` only won because of its >=10% cutoff, and whether
multi-move PV lookahead (`tightrope2`, `tightrope2_el`) beats single-move metrics
over the mover's next 2-3 actual moves in the game.

Uses existing `data/metrics.jsonl` + `data/lc0.jsonl` + Lichess server `[%eval]`
trajectories extracted from `data/lichess_2026-10_head.pgn` (zero new engine runs).
"""
from __future__ import annotations

import json
import math
import os
import re

import chess
import chess.pgn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


def wp_from_cp_white(cp_white: float | None, is_mate: bool, mate_sign: int, mover_is_white: bool) -> float | None:
    if is_mate:
        w_wp = 100.0 if mate_sign > 0 else 0.0
    elif cp_white is None:
        return None
    else:
        cp = max(-1000.0, min(1000.0, float(cp_white)))
        w_wp = 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)
    return w_wp if mover_is_white else (100.0 - w_wp)


def node_wp(node, mover_is_white: bool) -> float | None:
    ev = node.eval()
    if ev is None:
        return None
    w = ev.white()
    if w.is_mate():
        m = w.mate()
        if m == 0:
            # Checkmate already delivered on this ply: the side that just moved won
            sign = 1 if node.board().turn == chess.BLACK else -1
        else:
            sign = 1 if m > 0 else -1
        return wp_from_cp_white(None, True, sign, mover_is_white)
    return wp_from_cp_white(w.score(), False, 0, mover_is_white)


def extract_game_horizons(pgn_path: str, target_keys: dict[str, list[int]]) -> dict[tuple[str, int], dict]:
    """Extract Lichess server win% drops on mover's turn 0 (ply), turn 1 (ply+2), turn 2 (ply+4)."""
    wanted_ids = set(target_keys.keys())
    found: dict[tuple[str, int], dict] = {}
    site_re = re.compile(r'\[Site "https://lichess\.org/([A-Za-z0-9]{8})"\]')

    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        while len(found) < sum(len(v) for v in target_keys.values()):
            offset = f.tell()
            headers = chess.pgn.read_headers(f)
            if headers is None:
                break
            site = headers.get("Site", "")
            gid = site.rsplit("/", 1)[-1]
            if gid not in wanted_ids:
                # skip body quickly
                pos = f.tell()
                line = f.readline()
                while line and not line.startswith("[Event "):
                    pos = f.tell()
                    line = f.readline()
                if line.startswith("[Event "):
                    f.seek(pos)
                continue

            f.seek(offset)
            game = chess.pgn.read_game(f)
            if game is None:
                break
            nodes = list(game.mainline())
            for ply in target_keys[gid]:
                if ply >= len(nodes) or ply < 1:
                    continue
                mover_is_white = (ply % 2 == 0)
                # Before move `ply` is node `ply - 1`
                wp_before_0 = node_wp(nodes[ply - 1], mover_is_white)
                wp_after_0 = node_wp(nodes[ply], mover_is_white)
                d0 = max(0.0, wp_before_0 - wp_after_0) if (wp_before_0 is not None and wp_after_0 is not None) else np.nan
                played_0 = nodes[ply].move.uci()
                opp_reply = nodes[ply + 1].move.uci() if (ply + 1) < len(nodes) else None

                d1 = np.nan
                if (ply + 2) < len(nodes):
                    wp_before_1 = node_wp(nodes[ply + 1], mover_is_white)
                    wp_after_1 = node_wp(nodes[ply + 2], mover_is_white)
                    if wp_before_1 is not None and wp_after_1 is not None:
                        d1 = max(0.0, wp_before_1 - wp_after_1)

                d2 = np.nan
                if (ply + 4) < len(nodes):
                    wp_before_2 = node_wp(nodes[ply + 3], mover_is_white)
                    wp_after_2 = node_wp(nodes[ply + 4], mover_is_white)
                    if wp_before_2 is not None and wp_after_2 is not None:
                        d2 = max(0.0, wp_before_2 - wp_after_2)

                # Net win% position after 2 and 3 mover turns (from mover's POV)
                wp_end2 = node_wp(nodes[ply + 2], mover_is_white) if (ply + 2) < len(nodes) else np.nan
                wp_end3 = node_wp(nodes[ply + 4], mover_is_white) if (ply + 4) < len(nodes) else np.nan

                found[(gid, ply)] = {
                    "li_d0": d0,
                    "li_d1": d1,
                    "li_d2": d2,
                    "li_wp_before0": wp_before_0,
                    "li_wp_end2": wp_end2,
                    "li_wp_end3": wp_end3,
                    "actual_opp_reply": opp_reply,
                    "actual_m0": played_0,
                }
    return found


def auc(y, x) -> float:
    m = ~(pd.isna(y) | pd.isna(x))
    if m.sum() < 40 or len(set(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], x[m]))


def main():
    df = pd.DataFrame([json.loads(l) for l in open("data/metrics.jsonl")])
    lc = pd.DataFrame([json.loads(l) for l in open("data/lc0.jsonl")])
    df = df.merge(lc, on=["game_id", "ply"], how="left")

    p2_bm = df["p2_blunder_mass"].fillna(0)
    p2_el = df["p2_exp_loss"].fillna(0)
    df["tightrope2"] = 1 - (1 - df["p0_blunder_mass"]) * (1 - p2_bm)
    df["tightrope2_el"] = df["p0_exp_loss"] + p2_el
    df["neg_margin5"] = -df["p0_margin5"]
    # Rank-averaged blend of blunder_mass and exp_loss (parameter-free)
    df["blend_bm_el"] = 0.5 * df["p0_blunder_mass"].rank(pct=True) + 0.5 * df["p0_exp_loss"].rank(pct=True)

    target_keys: dict[str, list[int]] = {}
    for g, p in zip(df["game_id"], df["ply"]):
        target_keys.setdefault(g, []).append(int(p))

    horiz = extract_game_horizons("data/lichess_2026-10_head.pgn", target_keys)
    hdf = pd.DataFrame([{"game_id": k[0], "ply": k[1], **v} for k, v in horiz.items()])
    df = df.merge(hdf, on=["game_id", "ply"], how="left")

    # Did the game follow Stockfish's PV for the first 2 plies?
    def followed_pv2(r):
        pv = r["p0_pv"]
        if not isinstance(pv, list) or len(pv) < 2:
            return False
        return r["played"] == pv[0] and r.get("actual_opp_reply") == pv[1]

    df["followed_pv2"] = df.apply(followed_pv2, axis=1)

    candidates = [
        ("blunder_mass", "p0_blunder_mass", "Maia P(loss ≥ 10%)"),
        ("exp_loss", "p0_exp_loss", "Maia E[win% loss]"),
        ("mistake_mass", "p0_mistake_mass", "Maia P(loss ≥ 5%)"),
        ("blend_bm_el", "blend_bm_el", "50/50 batch rank blend (illustrative; not point-wise)"),
        ("tightrope2", "tightrope2", "2-turn PV P(≥1 blunder)"),
        ("tightrope2_el", "tightrope2_el", "2-turn PV sum of exp_loss"),
        ("margin5", "neg_margin5", "SF MultiPV narrowness (−margin5)"),
        ("sharp_lc0cal", "sharp_lc0cal", "Lc0 Elo-rescaled WDL sharpness"),
        ("sharp_lc0", "sharp_lc0", "Lc0 raw WDL sharpness"),
    ]

    lines = []
    P = lines.append
    P("# Check (1) — Multi-Threshold Severity & Multi-Move Horizon Results\n")
    P(f"- Matched games with Lichess multi-move `[%eval]` trajectories: **{df['li_d0'].notna().sum():,} / {len(df):,}** "
      f"(2-turn horizon available: **{df['li_d1'].notna().sum():,}**, 3-turn horizon available: **{df['li_d2'].notna().sum():,}**)")
    P(f"- How often both humans followed Stockfish's exact top PV line for 2 plies (`ply 0` + `ply 1`): **{df['followed_pv2'].mean():.1%}** ({int(df['followed_pv2'].sum())} / {len(df)})")
    P("- *Note:* `blend_bm_el` averages full-dataset percentile ranks (`rank(pct=True)`), so it is an illustrative reference rather than a deployable single-position formula.\n")

    # ------------------------------------------------------------------ Part A: Threshold sweep on Move 0 (Stockfish eval)
    thresholds = [5, 10, 15, 20, 30]
    P("## A. Threshold Sweep on Move 0 (Stockfish `played_loss ≥ T` win%)\n")
    base_str = ", ".join(f"`≥{t}%`: **{(df['p0_played_loss'] >= t).mean():.1%}** ({int((df['p0_played_loss'] >= t).sum())})" for t in thresholds)
    P(f"Base rates: {base_str}\n")

    hdr = "| Metric | Description | " + " | ".join(f"AUC ≥{t}%" for t in thresholds) + " | Mean AUC | Spearman vs loss |"
    P(hdr)
    P("|" + "---|" * (hdr.count("|") - 1))
    thresh_aucs: dict[str, list[float]] = {}
    for name, col, desc in candidates:
        aucs = [auc((df["p0_played_loss"] >= t).astype(int), df[col]) for t in thresholds]
        thresh_aucs[name] = aucs
        rho = spearmanr(df[col], df["p0_played_loss"], nan_policy="omit").statistic
        P(f"| `{name}` | {desc} | " + " | ".join(f"{a:.3f}" for a in aucs) + f" | **{np.mean(aucs):.3f}** | **{rho:.3f}** |")
    P("")

    # Also check against independent Lichess server eval on Move 0!
    P("### Cross-check against independent Lichess server `[%eval]` on Move 0 (`li_d0 ≥ T`)\n")
    hdr2 = "| Metric | " + " | ".join(f"Lichess AUC ≥{t}%" for t in thresholds) + " | Spearman vs `li_d0` |"
    P(hdr2)
    P("|" + "---|" * (hdr2.count("|") - 1))
    for name, col, _desc in candidates:
        aucs = [auc((df["li_d0"] >= t).astype(int), df[col]) for t in thresholds]
        rho = spearmanr(df[col], df["li_d0"], nan_policy="omit").statistic
        P(f"| `{name}` | " + " | ".join(f"{a:.3f}" for a in aucs) + f" | {rho:.3f} |")
    P("")

    # ------------------------------------------------------------------ Part B: Multi-move actual-game horizons
    P("## B. Multi-Move Horizon Test (Mover's Next 1, 2, and 3 Actual Moves in the Game)\n")
    d2 = df.dropna(subset=["li_d0", "li_d1"]).copy()
    d2["blun_1m"] = (d2["li_d0"] >= 10).astype(int)
    d2["blun_2m"] = (np.maximum(d2["li_d0"], d2["li_d1"]) >= 10).astype(int)
    d2["sum_2m"] = d2["li_d0"] + d2["li_d1"]

    d3 = df.dropna(subset=["li_d0", "li_d1", "li_d2"]).copy()
    d3["blun_3m"] = (np.maximum.reduce([d3["li_d0"], d3["li_d1"], d3["li_d2"]]) >= 10).astype(int)
    d3["sum_3m"] = d3["li_d0"] + d3["li_d1"] + d3["li_d2"]

    # Conditional future blunder: mover SURVIVED Move 1 (li_d0 < 10), did they blunder on Move 2?
    surv1 = d2[d2["li_d0"] < 10].copy()
    surv1["blun_turn2"] = (surv1["li_d1"] >= 10).astype(int)
    surv1_pv = surv1[surv1["followed_pv2"]].copy()

    surv1_3 = d3[d3["li_d0"] < 10].copy()
    surv1_3["blun_turn2or3"] = (np.maximum(surv1_3["li_d1"], surv1_3["li_d2"]) >= 10).astype(int)

    P(
        f"- Cumulative ≥10% blunder rates (Lichess server eval): **1 move**: {d2['blun_1m'].mean():.1%} (n={len(d2)}), "
        f"**within 2 moves**: {d2['blun_2m'].mean():.1%} (n={len(d2)}), "
        f"**within 3 moves**: {d3['blun_3m'].mean():.1%} (n={len(d3)})\n"
        f"- Conditional future blunder after surviving Move 1 (`li_d0 < 10%`): "
        f"**Move 2 blunder**: {surv1['blun_turn2'].mean():.1%} (n={len(surv1)}; on exact PV line: n={len(surv1_pv)}, rate={surv1_pv['blun_turn2'].mean():.1%}); "
        f"**Move 2 or 3 blunder**: {surv1_3['blun_turn2or3'].mean():.1%} (n={len(surv1_3)})\n"
    )

    P("| Metric | 1-Move Blunder AUC | 2-Move Blunder AUC | 3-Move Blunder AUC | 3-Move Total Loss $\\rho$ | Turn-2 Blunder \\| Survived Turn 1 (All) | Turn-2 Blunder \\| Exact PV Followed |")
    P("|---|---|---|---|---|---|---|")
    horiz_aucs: dict[str, list[float]] = {}
    extra_cols = candidates + [("p2_blunder_mass (alone)", "p2_blunder_mass", "PV ply-2 blunder_mass"), ("p2_exp_loss (alone)", "p2_exp_loss", "PV ply-2 exp_loss")]
    for name, col, _desc in extra_cols:
        a1 = auc(d2["blun_1m"], d2[col])
        a2 = auc(d2["blun_2m"], d2[col])
        a3 = auc(d3["blun_3m"], d3[col])
        rho3 = spearmanr(d3[col], d3["sum_3m"], nan_policy="omit").statistic
        ac_all = auc(surv1["blun_turn2"], surv1[col])
        ac_pv = auc(surv1_pv["blun_turn2"], surv1_pv[col])
        if name in thresh_aucs:
            horiz_aucs[name] = [a1, a2, a3]
        P(f"| `{name}` | {a1:.3f} | **{a2:.3f}** | **{a3:.3f}** | {rho3:.3f} | {ac_all:.3f} | {ac_pv:.3f} |")
    P("")

    # ------------------------------------------------------------------ Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    plot_metrics = [
        ("blunder_mass", "#1f77b4", "o-"),
        ("exp_loss", "#ff7f0e", "s-"),
        ("blend_bm_el", "#2ca02c", "^--"),
        ("mistake_mass", "#9467bd", "d:"),
        ("tightrope2", "#d62728", "v-"),
        ("margin5", "#7f7f7f", "o--"),
        ("sharp_lc0cal", "#8c564b", "s--"),
    ]
    for name, color, style in plot_metrics:
        ax1.plot(thresholds, thresh_aucs[name], style, color=color, linewidth=2, label=name)
    ax1.set_title("A. AUC Across Mistake/Blunder Thresholds (Move 0)")
    ax1.set_xlabel("Blunder definition: win-probability drop ≥ T (%)")
    ax1.set_ylabel("ROC-AUC")
    ax1.set_xticks(thresholds, [f"≥{t}%" for t in thresholds])
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    for name, color, style in plot_metrics:
        ax2.plot([1, 2, 3], horiz_aucs[name], style, color=color, linewidth=2, label=name)
    ax2.set_title("B. AUC Predicting ≥10% Blunder Within Mover's Next 1–3 Moves")
    ax2.set_xlabel("Game horizon (mover's next K moves)")
    ax2.set_ylabel("ROC-AUC (against Lichess server eval)")
    ax2.set_xticks([1, 2, 3], ["Next 1 move", "Next 2 moves", "Next 3 moves"])
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.suptitle("Stress-Testing blunder_mass vs. exp_loss and Multi-Move tightrope2", fontsize=12)
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig("results/thresholds_and_horizons.png", dpi=140)
    plt.close(fig)

    out_md = "\n".join(lines)
    with open("results/check1_thresholds_horizons.md", "w") as f:
        f.write(out_md)
    print(out_md)


if __name__ == "__main__":
    main()
