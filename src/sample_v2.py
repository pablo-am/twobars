"""Stage 2 Publication-Grade Sampler: ~10,000 unique-player positions across:
  * All 7 Elo tiers (`<1100`, `1100-1399`, `1400-1699`, `1700-1999`, `2000-2199`, `2200-2399`, `2400+`)
  * All 5 continuous eval regimes covering the entire active Miss % range (-5.95 to +8.00):
      - desperate:   -595 <= mover_cp < -300
      - defending:   -300 <= mover_cp < -75
      - equal:        -75 <= mover_cp <= +75
      - advantage:    +75 <  mover_cp <= +300
      - big_winning: +300 <  mover_cp <= +800
  * Dedicated cohorts for:
      - time_trouble (`clock < 20s`, boosting `<10s` scrambles)
      - classical (`tc == "classical"`, `clock >= 20s`)
      - opening (`ply 0..11`, verifying Maia-3 early-opening calibration empirically)
  * Strict MAX 1 position per game & MAX 1 position per unique player (0 player overlap).
  * Zero overlap with Phase-0 (`data/metrics.jsonl`) and Check-2 (`data/check2_metrics.jsonl`).
  * Stopping-time-unbiased uniform ply selection + deterministic stratified 70/30 train/test split.

Usage:
  .venv/bin/python src/sample_v2.py data/lichess_2026-10_head.pgn data/v2_positions.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random

import chess
import chess.pgn

MIN_PLY_MAIN = 12
MIN_CLOCK_NORMAL = 20.0

ELO_TIERS = [
    (0, 1100, "<1100"),
    (1100, 1400, "1100-1399"),
    (1400, 1700, "1400-1699"),
    (1700, 2000, "1700-1999"),
    (2000, 2200, "2000-2199"),
    (2200, 2400, "2200-2399"),
    (2400, 4000, "2400+"),
]
REGIMES = ("desperate", "defending", "equal", "advantage", "big_winning")
CORE_REGIMES = {"equal", "advantage", "defending"}


def elo_tier(elo: int) -> str:
    for lo, hi, name in ELO_TIERS:
        if lo <= elo < hi:
            return name
    return "2400+"


def parse_tc(tc: str) -> tuple[str | None, int, int]:
    if tc in ("-", "") or "+" not in tc:
        return None, 0, 0
    try:
        base, inc = (int(x) for x in tc.split("+"))
    except ValueError:
        return None, 0, 0
    est = base + 40 * inc
    if est < 180:
        return "bullet", base, inc
    if est < 480:
        return "blitz", base, inc
    if est < 1500:
        return "rapid", base, inc
    return "classical", base, inc


def wp_from_cp(cp: float) -> float:
    c = max(-1000.0, min(1000.0, float(cp)))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * c)) - 1.0)


def eval_cp_white(node) -> int | None:
    ev = node.eval()
    if ev is None:
        return None
    w = ev.white()
    return None if w.is_mate() else w.score()


def node_wp_mover(node, mover_is_white: bool) -> float | None:
    ev = node.eval()
    if ev is None:
        return None
    w = ev.white()
    if w.is_mate():
        m = w.mate()
        if m == 0:
            sign = 1 if node.board().turn == chess.BLACK else -1
        else:
            sign = 1 if m > 0 else -1
        w_wp = 100.0 if sign > 0 else 0.0
    else:
        w_wp = wp_from_cp(w.score())
    return w_wp if mover_is_white else (100.0 - w_wp)


def classify_regime(mover_cp: int) -> str | None:
    if -595 <= mover_cp < -300:
        return "desperate"
    if -300 <= mover_cp < -75:
        return "defending"
    if -75 <= mover_cp <= 75:
        return "equal"
    if 75 < mover_cp <= 300:
        return "advantage"
    if 300 < mover_cp <= 800:
        return "big_winning"
    return None


def load_excluded_games(paths: list[str]) -> set[str]:
    excl = set()
    for p in paths:
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    try:
                        excl.add(json.loads(line)["game_id"])
                    except Exception:
                        pass
    return excl


def extract_candidate_ply(
    game: chess.pgn.Game,
    rng: random.Random,
    *,
    opening_mode: bool = False,
) -> dict | None:
    """Uniformly sample 1 valid evaluated+clocked ply from a game."""
    h = game.headers
    if h.get("Variant", "Standard") != "Standard":
        return None
    if h.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
        return None
    try:
        welo, belo = int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return None
    tc, base_sec, inc_sec = parse_tc(h.get("TimeControl", "-"))
    if tc is None or tc == "bullet":
        return None

    nodes = list(game.mainline())
    min_len = 8 if opening_mode else (MIN_PLY_MAIN + 4)
    if len(nodes) < min_len or nodes[0].eval() is None or nodes[0].clock() is None:
        return None

    valid_indices = []
    prev_cp_white = 20
    clocks = {chess.WHITE: None, chess.BLACK: None}
    board = game.board()
    snapshots = {}
    moves_so_far: list[str] = []

    for i, node in enumerate(nodes):
        mover = board.turn
        # Clock before move i: at ply 0/1 use base_sec if clock not yet recorded
        clk_now = clocks[mover] if clocks[mover] is not None else (float(base_sec) if i < 2 else None)
        in_window = (0 <= i < MIN_PLY_MAIN) if opening_mode else (i >= MIN_PLY_MAIN)
        if in_window and prev_cp_white is not None and clk_now is not None:
            valid_indices.append(i)
            snapshots[i] = (
                mover,
                prev_cp_white,
                float(clk_now),
                float(clocks[not mover]) if clocks[not mover] is not None else float(base_sec),
                board.fen(),
                list(moves_so_far),
            )
        prev_cp_white = eval_cp_white(node)
        clk = node.clock()
        if clk is not None:
            clocks[mover] = clk
        moves_so_far.append(node.move.uci())
        board.push(node.move)

    if not valid_indices:
        return None

    idx = rng.choice(valid_indices)
    mover, cp_white, mover_clk, opp_clk, fen, moves_before = snapshots[idx]
    mover_is_white = mover == chess.WHITE
    mover_cp = cp_white if mover_is_white else -cp_white
    regime = classify_regime(mover_cp)
    if regime is None:
        return None

    mover_elo = welo if mover_is_white else belo
    opp_elo = belo if mover_is_white else welo
    player = h.get("White", "") if mover_is_white else h.get("Black", "")
    opp_player = h.get("Black", "") if mover_is_white else h.get("White", "")
    if not player:
        return None

    wp_b0 = wp_from_cp(mover_cp)
    wp_a0 = node_wp_mover(nodes[idx], mover_is_white)
    if wp_a0 is None:
        return None
    li_d0 = max(0.0, wp_b0 - wp_a0)

    return {
        "game_id": h.get("Site", "").rsplit("/", 1)[-1],
        "ply": idx,
        "fen": fen,
        "moves_before": moves_before,
        "mover": "w" if mover_is_white else "b",
        "player": player,
        "opp_player": opp_player,
        "mover_elo": mover_elo,
        "opp_elo": opp_elo,
        "tier": elo_tier(mover_elo),
        "regime": regime,
        "tc": tc,
        "time_control": h.get("TimeControl"),
        "base_sec": base_sec,
        "inc_sec": inc_sec,
        "mover_clock": mover_clk,
        "opp_clock": opp_clk,
        "is_time_trouble": mover_clk < MIN_CLOCK_NORMAL,
        "lichess_cp_white": cp_white,
        "mover_cp": mover_cp,
        "li_wp_before": round(wp_b0, 3),
        "li_wp_after": round(wp_a0, 3),
        "li_d0": round(li_d0, 3),
        "played": nodes[idx].move.uci(),
        "result": h.get("Result"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn")
    ap.add_argument("out")
    ap.add_argument("--core-per-cell", type=int, default=260, help="Target per (tier, {equal,advantage,defending}) cell")
    ap.add_argument("--tail-per-cell", type=int, default=140, help="Target per (tier, {big_winning,desperate}) cell")
    ap.add_argument("--tt-target", type=int, default=1000, help="Target for clock < 20s cohort (distributed across tiers)")
    ap.add_argument("--classical-target", type=int, default=550, help="Target for classical cohort (clock >= 20s)")
    ap.add_argument("--opening-target", type=int, default=500, help="Target for ply 0..11 opening validation cohort")
    ap.add_argument("--seed", type=int, default=202602)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    excluded = load_excluded_games(["data/metrics.jsonl", "data/check2_metrics.jsonl"])
    print(f"Excluding {len(excluded):,} Phase-0 / Check-2 games", flush=True)

    # Fast single-pass scan collecting offsets of evaluated non-bullet standard games
    # Priority buckets ensure rare 2400+ and classical games are visited before common games claim players
    pri_2400 = []
    pri_classical = []
    pri_other = []

    with open(args.pgn, encoding="utf-8", errors="replace") as f:
        cur_off = 0
        cur_id = ""
        cur_w = cur_b = 0
        cur_tc = ""
        cur_var = "Standard"
        cur_res = ""
        has_ev = False
        in_game = False

        def _flush():
            if not in_game or not has_ev:
                return
            if cur_var != "Standard" or cur_res not in ("1-0", "0-1", "1/2-1/2"):
                return
            if not cur_id or cur_id in excluded:
                return
            tc_cat, _, _ = parse_tc(cur_tc)
            if tc_cat is None or tc_cat == "bullet":
                return
            if cur_w >= 2400 or cur_b >= 2400:
                pri_2400.append(cur_off)
            elif tc_cat == "classical":
                pri_classical.append(cur_off)
            else:
                pri_other.append(cur_off)

        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                _flush()
                break
            if line.startswith("[Event "):
                _flush()
                in_game = True
                cur_off = off
                cur_id = ""
                cur_w = cur_b = 0
                cur_tc = ""
                cur_var = "Standard"
                cur_res = ""
                has_ev = False
            elif line.startswith('[Site "'):
                cur_id = line.split('"')[1].rsplit("/", 1)[-1]
            elif line.startswith('[WhiteElo "'):
                try:
                    cur_w = int(line.split('"')[1])
                except ValueError:
                    pass
            elif line.startswith('[BlackElo "'):
                try:
                    cur_b = int(line.split('"')[1])
                except ValueError:
                    pass
            elif line.startswith('[TimeControl "'):
                cur_tc = line.split('"')[1]
            elif line.startswith('[Variant "'):
                cur_var = line.split('"')[1]
            elif line.startswith('[Result "'):
                cur_res = line.split('"')[1]
            elif "[%eval " in line:
                has_ev = True

    rng.shuffle(pri_2400)
    rng.shuffle(pri_classical)
    rng.shuffle(pri_other)
    print(
        f"Eligible evaluated games: 2400+={len(pri_2400):,}, classical={len(pri_classical):,}, other={len(pri_other):,}",
        flush=True,
    )

    cell_targets = {}
    for _, _, t in ELO_TIERS:
        for reg in REGIMES:
            cell_targets[(t, reg)] = args.core_per_cell if reg in CORE_REGIMES else args.tail_per_cell
    tt_per_tier = max(40, args.tt_target // len(ELO_TIERS))
    open_per_tier = max(40, args.opening_target // len(ELO_TIERS))

    cell_counts = collections.Counter()
    tt_counts = collections.Counter()
    open_counts = collections.Counter()
    classical_count = 0
    seen_players: set[str] = set()
    seen_games: set[str] = set()
    picked: list[dict] = []

    def all_done() -> bool:
        if any(cell_counts[k] < v for k, v in cell_targets.items()):
            return False
        if sum(tt_counts.values()) < args.tt_target:
            return False
        if classical_count < args.classical_target:
            return False
        if sum(open_counts.values()) < args.opening_target:
            return False
        return True

    # Visit priority order: 2400+ -> classical -> shuffled general pool
    all_offsets = pri_2400 + pri_classical + pri_other
    with open(args.pgn, encoding="utf-8", errors="replace") as f:
        for idx_off, off in enumerate(all_offsets):
            if all_done():
                break
            f.seek(off)
            game = chess.pgn.read_game(f)
            if game is None:
                continue
            gid = game.headers.get("Site", "").rsplit("/", 1)[-1]
            if not gid or gid in seen_games or gid in excluded:
                continue

            # Decide whether to draw an opening ply (~8% chance when opening quota still open and non-priority)
            need_open = sum(open_counts.values()) < args.opening_target
            is_pri = idx_off < (len(pri_2400) + len(pri_classical))
            try_opening = need_open and (not is_pri) and (rng.random() < 0.08)

            row = extract_candidate_ply(game, rng, opening_mode=try_opening)
            if row is None:
                continue
            if row["player"] in seen_players:
                continue

            t = row["tier"]
            reg = row["regime"]
            accepted_cohort = None

            if try_opening:
                if open_counts[t] < open_per_tier + 15 and sum(open_counts.values()) < args.opening_target:
                    open_counts[t] += 1
                    accepted_cohort = "opening"
            elif row["tc"] == "classical" and not row["is_time_trouble"] and classical_count < args.classical_target:
                classical_count += 1
                accepted_cohort = "classical"
            elif row["is_time_trouble"]:
                if tt_counts[t] < tt_per_tier + 40 and sum(tt_counts.values()) < args.tt_target:
                    tt_counts[t] += 1
                    accepted_cohort = "time_trouble"
            else:
                if cell_counts[(t, reg)] < cell_targets[(t, reg)]:
                    cell_counts[(t, reg)] += 1
                    accepted_cohort = "normal"

            if accepted_cohort is not None:
                row["cohort"] = accepted_cohort
                seen_players.add(row["player"])
                seen_games.add(gid)
                picked.append(row)

            if (idx_off + 1) % 8000 == 0:
                print(
                    f"  scanned {idx_off+1:,}/{len(all_offsets):,} -> picked={len(picked):,} "
                    f"(normal={sum(cell_counts.values())}, tt={sum(tt_counts.values())}, "
                    f"classical={classical_count}, open={sum(open_counts.values())})",
                    flush=True,
                )

    # Assign strict player-disjoint stratified 70/30 train/test split upfront
    by_stratum = collections.defaultdict(list)
    for row in picked:
        key = (row["cohort"], row["tier"], row["regime"])
        by_stratum[key].append(row)

    for key, grp in sorted(by_stratum.items()):
        rng.shuffle(grp)
        n_test = max(1, int(round(len(grp) * 0.30))) if len(grp) >= 3 else 0
        for i, r in enumerate(grp):
            r["split"] = "test" if i < n_test else "train"

    rng.shuffle(picked)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as out_f:
        for r in picked:
            out_f.write(json.dumps(r) + "\n")

    n_tr = sum(1 for r in picked if r["split"] == "train")
    n_te = sum(1 for r in picked if r["split"] == "test")
    n_lt10 = sum(1 for r in picked if r["mover_clock"] < 10.0)
    print(f"\nSaved {len(picked):,} unique-player positions to {args.out} (train={n_tr:,}, test={n_te:,}, <10s={n_lt10:,})", flush=True)
    print("Tier counts (all cohorts):", dict(collections.Counter(r["tier"] for r in picked)))
    print("Regime counts (all cohorts):", dict(collections.Counter(r["regime"] for r in picked)))
    print("TC counts (all cohorts):", dict(collections.Counter(r["tc"] for r in picked)))
    print("Cohort counts:", dict(collections.Counter(r["cohort"] for r in picked)))
    for _, _, t in ELO_TIERS:
        cs = {reg: cell_counts[(t, reg)] for reg in REGIMES}
        print(f"  normal {t:<10}: {cs} (sum={sum(cs.values())})")


if __name__ == "__main__":
    main()
