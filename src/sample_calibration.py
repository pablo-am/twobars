"""Sample a clean, player-deduplicated calibration, depth, and clock-pressure benchmark.

Design improvements over Phase 0 / Check 2:
  * Excludes all games already used in Phase 0 (`data/metrics.jsonl`) and Check 2 (`data/check2_metrics.jsonl`).
  * Enforces MAX 1 position per game and MAX 1 position per player (strictly preventing player clustering).
  * Breaks stopping-time selection bias by picking 1 random ply >= 12 uniformly from the whole game
    *before* checking its eval regime (rather than sampling only from equal plies).
  * Covers all 7 fine Elo tiers (`<1100`, `1100-1399`, `1400-1699`, `1700-1999`, `2000-2199`, `2200-2399`, `2400+`)
    x 3 eval regimes (`equal` |cp|<=50, `winning` +100..+300, `defending` -300..-100) for `clock >= 20s`,
    PLUS a dedicated `time_trouble` (`clock < 20s`) cohort across coarse bands.
  * Stores full move history (`moves_before`) for threefold-repetition-aware Stockfish evaluation,
    plus independent Lichess server `[%eval]` win% drop (`li_d0`) and clock/increment metadata.

Usage:
  .venv/bin/python src/sample_calibration.py data/lichess_2026-10_head.pgn data/calibration_positions.jsonl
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

MIN_PLY = 12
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
COARSE_BANDS = [(0, 1200, "<1200"), (1200, 1600, "1200-1599"), (1600, 2000, "1600-1999"), (2000, 4000, "2000+")]
REGIMES = ("equal", "winning", "defending")


def elo_tier(elo: int) -> str:
    for lo, hi, name in ELO_TIERS:
        if lo <= elo < hi:
            return name
    return "2400+"


def coarse_band(elo: int) -> str:
    for lo, hi, name in COARSE_BANDS:
        if lo <= elo < hi:
            return name
    return "2000+"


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
    if abs(mover_cp) <= 50:
        return "equal"
    if 100 <= mover_cp <= 300:
        return "winning"
    if -300 <= mover_cp <= -100:
        return "defending"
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


def sample_one_ply(game: chess.pgn.Game, rng: random.Random) -> dict | None:
    """Pick 1 random ply >= MIN_PLY uniformly from all evaluated+clocked plies of the game."""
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
    if len(nodes) < MIN_PLY + 4 or nodes[0].eval() is None or nodes[0].clock() is None:
        return None

    # Walk game collecting valid plies with non-mate pre-move eval and valid clocks
    valid_indices = []
    prev_cp_white = 20
    clocks = {chess.WHITE: None, chess.BLACK: None}
    board = game.board()
    snapshots = {}
    moves_so_far: list[str] = []

    for i, node in enumerate(nodes):
        mover = board.turn
        if i >= MIN_PLY and prev_cp_white is not None and clocks[mover] is not None:
            valid_indices.append(i)
            snapshots[i] = (
                mover,
                prev_cp_white,
                float(clocks[mover]),
                float(clocks[not mover]) if clocks[not mover] is not None else None,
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

    # Uniformly pick ONE ply across the entire game BEFORE checking eval regime (breaks stopping-time bias)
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
        "band": coarse_band(mover_elo),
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
    ap.add_argument("--per-cell", type=int, default=100, help="Target per (elo_tier, eval_regime) cell for clock >= 20s")
    ap.add_argument("--tt-per-band", type=int, default=150, help="Target per coarse band for clock < 20s time-trouble cohort")
    ap.add_argument("--max-per-player", type=int, default=1, help="Max positions per player (default 1)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    excluded = load_excluded_games(["data/metrics.jsonl", "data/check2_metrics.jsonl"])
    print(f"Excluding {len(excluded):,} Phase-0 / Check-2 games", flush=True)

    # First pass: collect eligible game offsets with %eval in a single fast scan, then shuffle game order
    # so we don't bias toward the first minutes of the PGN file!
    offsets = []
    with open(args.pgn, encoding="utf-8", errors="replace") as f:
        while True:
            off = f.tell()
            headers = chess.pgn.read_headers(f)
            if headers is None:
                break
            end = f.tell()
            if headers.get("Variant", "Standard") != "Standard":
                continue
            gid = headers.get("Site", "").rsplit("/", 1)[-1]
            if gid in excluded:
                continue
            tc, _, _ = parse_tc(headers.get("TimeControl", "-"))
            if tc is None or tc == "bullet":
                continue
            f.seek(off)
            raw = f.read(end - off)
            if "%eval" not in raw:
                continue
            offsets.append((off, headers.get("WhiteElo", "0"), headers.get("BlackElo", "0")))

    print(f"Found {len(offsets):,} fresh non-bullet evaluated games; shuffling...", flush=True)
    rng.shuffle(offsets)

    main_buckets: dict[tuple[str, str], list] = collections.defaultdict(list)
    tt_buckets: dict[str, list] = collections.defaultdict(list)
    player_counts: dict[str, int] = collections.defaultdict(int)
    seen_games: set[str] = set()

    tier_names = [t[2] for t in ELO_TIERS]
    band_names = [b[2] for b in COARSE_BANDS]

    parsed = 0
    with open(args.pgn, encoding="utf-8", errors="replace") as f:
        for off, ws, bs in offsets:
            need_main_tiers = {
                t for t in tier_names if any(len(main_buckets[(t, reg)]) < args.per_cell for reg in REGIMES)
            }
            need_tt_bands = {b for b in band_names if len(tt_buckets[b]) < args.tt_per_band}
            if not need_main_tiers and not need_tt_bands:
                break

            try:
                we, be = int(ws), int(bs)
            except ValueError:
                continue
            # Cheap skip if neither player's tier/band is still needed
            if (
                elo_tier(we) not in need_main_tiers
                and elo_tier(be) not in need_main_tiers
                and coarse_band(we) not in need_tt_bands
                and coarse_band(be) not in need_tt_bands
            ):
                continue

            f.seek(off)
            try:
                game = chess.pgn.read_game(f)
            except Exception:
                continue
            if game is None:
                continue
            parsed += 1
            rec = sample_one_ply(game, rng)
            if rec is None:
                continue
            gid = rec["game_id"]
            pl = rec["player"]
            if gid in seen_games or player_counts[pl] >= args.max_per_player:
                continue

            if rec["is_time_trouble"]:
                b = rec["band"]
                if len(tt_buckets[b]) < args.tt_per_band:
                    rec["cohort"] = "time_trouble"
                    tt_buckets[b].append(rec)
                    seen_games.add(gid)
                    player_counts[pl] += 1
            else:
                key = (rec["tier"], rec["regime"])
                if len(main_buckets[key]) < args.per_cell:
                    rec["cohort"] = "main"
                    main_buckets[key].append(rec)
                    seen_games.add(gid)
                    player_counts[pl] += 1

    all_recs = [r for t in tier_names for reg in REGIMES for r in main_buckets[(t, reg)]] + [
        r for b in band_names for r in tt_buckets[b]
    ]
    rng.shuffle(all_recs)
    with open(args.out, "w") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")

    print(f"Parsed {parsed:,} games -> sampled {len(all_recs):,} positions ({len(seen_games):,} games, {len(player_counts):,} unique players)")
    print("Main (clock >= 20s) counts by tier x regime:")
    for t in tier_names:
        counts = ", ".join(f"{reg}={len(main_buckets[(t, reg)])}" for reg in REGIMES)
        print(f"  {t:10s}: {counts}")
    print("Time-trouble (clock < 20s) counts by band:", {b: len(tt_buckets[b]) for b in band_names})

    # Verify stopping-time bias is broken on equal positions!
    eq_recs = [r for r in all_recs if r["cohort"] == "main" and r["regime"] == "equal"]
    scores = [0.5 if r["result"] == "1/2-1/2" else (1.0 if (r["result"] == "1-0") == (r["mover"] == "w") else 0.0) for r in eq_recs]
    elo_diffs = [r["mover_elo"] - r["opp_elo"] for r in eq_recs]
    print(f"Equal cohort sanity (n={len(eq_recs)}): mean mover_score={sum(scores)/len(scores):.4f}, mean elo_diff={sum(elo_diffs)/len(elo_diffs):+.2f}")


if __name__ == "__main__":
    main()
