"""Sample Check (2) cohorts from the local Lichess PGN dump:

Cohort 1 (`winning`): Winning conversion positions across all rating bands
  * mover's Lichess server eval is between +100 and +300 cp (+1.00 to +3.00 pawns)
  * stratified 200 per band across <1200, 1200-1599, 1600-1999, 2000+ (800 total)

Cohort 2 (`high_elo`): High-rated players (mover_elo >= 2200), split into:
  * `high_equal`: |eval| <= 50 cp, targeting up to 350 in 2200-2399 and up to 350 in 2400+
  * `high_winning`: +100 <= mover_cp <= +300 cp, targeting up to 200 in 2200-2399 and up to 200 in 2400+

Also records Lichess server `[%eval]` drops for the mover's next 1-3 turns directly
during sampling so multi-move horizon labels come for free.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random

import chess
import chess.pgn

MIN_PLY = 12
MIN_CLOCK = 20

BANDS = [(0, 1200, "<1200"), (1200, 1600, "1200-1599"), (1600, 2000, "1600-1999"), (2000, 4000, "2000+")]


def band(elo: int) -> str:
    for lo, hi, name in BANDS:
        if lo <= elo < hi:
            return name
    return "2000+"


def high_band(elo: int) -> str:
    return "2400+" if elo >= 2400 else "2200-2399"


def tc_category(tc: str) -> str | None:
    if tc in ("-", "") or "+" not in tc:
        return None
    base, inc = (int(x) for x in tc.split("+"))
    est = base + 40 * inc
    if est < 180:
        return "bullet"
    if est < 480:
        return "blitz"
    if est < 1500:
        return "rapid"
    return "classical"


def wp_from_cp(cp_mover: float) -> float:
    cp = max(-1000.0, min(1000.0, float(cp_mover)))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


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
        w_wp = 100.0 if w.mate() > 0 else 0.0
    else:
        w_wp = wp_from_cp(w.score())
    return w_wp if mover_is_white else (100.0 - w_wp)


def extract_candidates(game: chess.pgn.Game, rng: random.Random):
    h = game.headers
    if h.get("Variant", "Standard") != "Standard":
        return [], []
    try:
        welo, belo = int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return [], []
    tc = tc_category(h.get("TimeControl", "-"))
    if tc is None or tc == "bullet":
        return [], []

    nodes = list(game.mainline())
    if len(nodes) < MIN_PLY + 4 or nodes[0].eval() is None or nodes[0].clock() is None:
        return [], []

    win_cands = []
    high_cands = []
    prev_cp_white = 20
    clocks = {chess.WHITE: None, chess.BLACK: None}
    board = game.board()

    for i, node in enumerate(nodes):
        mover = board.turn
        mover_is_white = (mover == chess.WHITE)
        mover_elo = welo if mover_is_white else belo
        opp_elo = belo if mover_is_white else welo

        if (
            i >= MIN_PLY
            and prev_cp_white is not None
            and clocks[mover] is not None
            and clocks[mover] >= MIN_CLOCK
        ):
            mover_cp = prev_cp_white if mover_is_white else -prev_cp_white
            is_winning = 100 <= mover_cp <= 300
            is_equal = abs(mover_cp) <= 50

            if is_winning or (mover_elo >= 2200 and is_equal):
                wp_b0 = wp_from_cp(mover_cp)
                wp_a0 = node_wp_mover(nodes[i], mover_is_white)
                li_d0 = max(0.0, wp_b0 - wp_a0) if wp_a0 is not None else None
                li_d1 = None
                if (i + 2) < len(nodes):
                    b1 = node_wp_mover(nodes[i + 1], mover_is_white)
                    a1 = node_wp_mover(nodes[i + 2], mover_is_white)
                    if b1 is not None and a1 is not None:
                        li_d1 = max(0.0, b1 - a1)

                rec = {
                    "game_id": h.get("Site", "").rsplit("/", 1)[-1],
                    "ply": i,
                    "fen": board.fen(),
                    "mover": "w" if mover_is_white else "b",
                    "mover_elo": mover_elo,
                    "opp_elo": opp_elo,
                    "band": band(mover_elo),
                    "high_band": high_band(mover_elo) if mover_elo >= 2200 else None,
                    "tc": tc,
                    "time_control": h.get("TimeControl"),
                    "mover_clock": clocks[mover],
                    "opp_clock": clocks[not mover],
                    "lichess_cp_white": prev_cp_white,
                    "mover_cp": mover_cp,
                    "played": node.move.uci(),
                    "result": h.get("Result"),
                    "li_d0": li_d0,
                    "li_d1": li_d1,
                }
                if is_winning:
                    win_cands.append({**rec, "cohort": "winning"})
                if mover_elo >= 2200:
                    sub = "high_equal" if is_equal else "high_winning"
                    high_cands.append({**rec, "cohort": sub})

        prev_cp_white = eval_cp_white(node)
        clk = node.clock()
        if clk is not None:
            clocks[mover] = clk
        board.push(node.move)

    rng.shuffle(win_cands)
    rng.shuffle(high_cands)
    return win_cands[:2], high_cands[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn")
    ap.add_argument("out")
    ap.add_argument("--win-per-band", type=int, default=200)
    ap.add_argument("--high-eq-per-tier", type=int, default=300)
    ap.add_argument("--high-win-per-tier", type=int, default=150)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    win_buckets = collections.defaultdict(list)
    high_eq_buckets = collections.defaultdict(list)
    high_win_buckets = collections.defaultdict(list)
    seen_keys = set()

    scanned = evald = 0
    with open(args.pgn, encoding="utf-8", errors="replace") as f:
        while True:
            offset = f.tell()
            headers = chess.pgn.read_headers(f)
            if headers is None:
                break
            end = f.tell()
            scanned += 1

            # Check if we still need general bands or only >=2200 games
            need_general = any(len(win_buckets[b[2]]) < args.win_per_band for b in BANDS)
            need_high = (
                any(len(high_eq_buckets[t]) < args.high_eq_per_tier for t in ("2200-2399", "2400+"))
                or any(len(high_win_buckets[t]) < args.high_win_per_tier for t in ("2200-2399", "2400+"))
            )
            if not need_general and not need_high:
                break

            try:
                welo = int(headers.get("WhiteElo", "0"))
                belo = int(headers.get("BlackElo", "0"))
            except ValueError:
                welo = belo = 0

            if not need_general and max(welo, belo) < 2200:
                continue

            f.seek(offset)
            raw = f.read(end - offset)
            if "%eval" not in raw:
                continue

            evald += 1
            f.seek(offset)
            try:
                game = chess.pgn.read_game(f)
            except Exception:
                f.seek(end)
                continue
            if game is None:
                break

            wc, hc = extract_candidates(game, rng)
            for r in wc:
                k = (r["game_id"], r["ply"])
                if k not in seen_keys and len(win_buckets[r["band"]]) < args.win_per_band:
                    win_buckets[r["band"]].append(r)
                    seen_keys.add(k)
            for r in hc:
                k = (r["game_id"], r["ply"])
                hb = r["high_band"]
                if k in seen_keys:
                    continue
                if r["cohort"] == "high_equal" and len(high_eq_buckets[hb]) < args.high_eq_per_tier:
                    high_eq_buckets[hb].append(r)
                    seen_keys.add(k)
                elif r["cohort"] == "high_winning" and len(high_win_buckets[hb]) < args.high_win_per_tier:
                    high_win_buckets[hb].append(r)
                    seen_keys.add(k)

    all_recs = (
        [r for b in BANDS for r in win_buckets[b[2]]]
        + [r for t in ("2200-2399", "2400+") for r in high_eq_buckets[t]]
        + [r for t in ("2200-2399", "2400+") for r in high_win_buckets[t]]
    )
    rng.shuffle(all_recs)
    with open(args.out, "w") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")

    print(f"games scanned={scanned:,} eval_games_parsed={evald:,} total_sampled={len(all_recs):,}")
    print("winning (+1..+3) by band:", {b[2]: len(win_buckets[b[2]]) for b in BANDS})
    print("2200+ equal by tier:", {t: len(high_eq_buckets[t]) for t in ("2200-2399", "2400+")})
    print("2200+ winning by tier:", {t: len(high_win_buckets[t]) for t in ("2200-2399", "2400+")})


if __name__ == "__main__":
    main()
