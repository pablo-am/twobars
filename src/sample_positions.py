"""Sample roughly-equal positions from a Lichess PGN dump.

A candidate position is the position *before* a human move where:
  * the game has Lichess server evals ([%eval]) and clocks ([%clk]),
  * Lichess' eval of that position is within +/- MAX_CP centipawns (no mate scores),
  * ply >= MIN_PLY (skip the most theoretical opening moves),
  * the mover has at least MIN_CLOCK seconds left (skip pure time-scramble noise).

Note: in Lichess PGNs the comment after a move holds the eval of the position
*after* that move and the mover's clock *after* that move.

Output: JSONL, one record per position, stratified across rating bands.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

import chess
import chess.pgn

MAX_CP = 50
MIN_PLY = 12
MIN_CLOCK = 20
PER_GAME = 2

RATING_BANDS = [(0, 1200, "<1200"), (1200, 1600, "1200-1599"), (1600, 2000, "1600-1999"), (2000, 4000, "2000+")]


def band(elo: int) -> str:
    for lo, hi, name in RATING_BANDS:
        if lo <= elo < hi:
            return name
    return "2000+"


def tc_category(tc: str) -> str | None:
    if tc in ("-", "") or "+" not in tc:
        return None
    base, inc = (int(x) for x in tc.split("+"))
    est = base + 40 * inc  # Lichess' own estimated-duration formula
    if est < 180:
        return "bullet"
    if est < 480:
        return "blitz"
    if est < 1500:
        return "rapid"
    return "classical"


def candidates_from_game(game: chess.pgn.Game, rng: random.Random):
    h = game.headers
    if h.get("Variant", "Standard") != "Standard":
        return []
    try:
        welo, belo = int(h["WhiteElo"]), int(h["BlackElo"])
    except (KeyError, ValueError):
        return []
    tc = tc_category(h.get("TimeControl", "-"))
    if tc is None or tc == "bullet":
        return []

    nodes = list(game.mainline())
    if len(nodes) < MIN_PLY + 4 or nodes[0].eval() is None or nodes[0].clock() is None:
        return []

    # evals[i] = eval of position after ply i (i=0 is start position, assumed 0.20)
    out = []
    prev_eval_cp = 20
    clocks = {chess.WHITE: None, chess.BLACK: None}
    board = game.board()
    for i, node in enumerate(nodes):
        mover = board.turn
        ply = i  # number of plies already played before this move
        if (
            ply >= MIN_PLY
            and prev_eval_cp is not None
            and abs(prev_eval_cp) <= MAX_CP
            and clocks[mover] is not None
            and clocks[mover] >= MIN_CLOCK
        ):
            mover_elo = welo if mover == chess.WHITE else belo
            opp_elo = belo if mover == chess.WHITE else welo
            opp_clock = clocks[not mover]
            out.append(
                {
                    "game_id": h.get("Site", "").rsplit("/", 1)[-1],
                    "ply": ply,
                    "fen": board.fen(),
                    "mover": "w" if mover == chess.WHITE else "b",
                    "mover_elo": mover_elo,
                    "opp_elo": opp_elo,
                    "band": band(mover_elo),
                    "tc": tc,
                    "time_control": h.get("TimeControl"),
                    "mover_clock": clocks[mover],
                    "opp_clock": opp_clock,
                    "lichess_cp_white": prev_eval_cp,
                    "played": node.move.uci(),
                    "result": h.get("Result"),
                }
            )
        # advance
        ev = node.eval()
        if ev is None:
            prev_eval_cp = None
        else:
            w = ev.white()
            prev_eval_cp = None if w.is_mate() else w.score()
        clk = node.clock()
        if clk is not None:
            clocks[mover] = clk
        board.push(node.move)
    rng.shuffle(out)
    return out[:PER_GAME]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn")
    ap.add_argument("out")
    ap.add_argument("--per-band", type=int, default=2500)
    ap.add_argument("--max-games", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    buckets: dict[str, list] = defaultdict(list)
    seen = evald = 0
    with open(args.pgn, encoding="utf-8", errors="replace") as f:
        while seen < args.max_games:
            # Cheap pre-filter: only fully parse games that contain evals.
            offset = f.tell()
            headers = chess.pgn.read_headers(f)
            if headers is None:
                break
            seen += 1
            end = f.tell()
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
            for rec in candidates_from_game(game, rng):
                if len(buckets[rec["band"]]) < args.per_band:
                    buckets[rec["band"]].append(rec)
            if all(len(buckets[b[2]]) >= args.per_band for b in RATING_BANDS):
                break

    recs = [r for b in RATING_BANDS for r in buckets[b[2]]]
    rng.shuffle(recs)
    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"games scanned={seen} with_evals={evald} positions={len(recs)}")
    for b in RATING_BANDS:
        print(f"  {b[2]:>10}: {len(buckets[b[2]])}")


if __name__ == "__main__":
    main()
