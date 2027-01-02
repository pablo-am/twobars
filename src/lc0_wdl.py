"""Leela (Lc0) WDL pass: raw and rating-calibrated win/draw/loss for each position.

To avoid re-initializing Lc0's search on every move (which costs ~1.5s per setoption),
we run two clean sequential passes over the dataset on the Metal GPU:
  1. Raw network WDL (`WDLCalibrationElo=0`), configured once at the start.
  2. Rating-calibrated WDL (`WDLCalibrationElo` grouped into 50-Elo buckets), so
     `configure` + `ucinewgame` is called only ~25 times total instead of per move.

Usage:
  python src/lc0_wdl.py data/pilot_positions.jsonl data/lc0.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import chess
import chess.engine

sys.path.insert(0, os.path.dirname(__file__))
from compute_metrics import jk_sharpness  # noqa: E402

WEIGHTS = os.environ.get(
    "LC0_WEIGHTS",
    os.path.join(os.path.dirname(__file__), "..", "nets", "t1-256x10-distilled-swa-2432500.pb.gz"),
)
NODES = int(os.environ.get("LC0_NODES", 24))


def eval_wdl(engine: chess.engine.SimpleEngine, board: chess.Board) -> tuple[float, float, float]:
    info = engine.analyse(board, chess.engine.Limit(nodes=NODES))
    w, d, l = (x / 1000 for x in info["wdl"].pov(board.turn))
    return w, d, l


def elo_bucket(r: dict) -> int:
    avg = (r["mover_elo"] + r["opp_elo"]) / 2.0
    return max(1000, min(2800, int(round(avg / 50.0) * 50)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("positions")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.positions)]
    if args.limit:
        recs = recs[: args.limit]

    eng = chess.engine.SimpleEngine.popen_uci(
        ["lc0", f"--weights={WEIGHTS}", "--threads=2", "--minibatch-size=8", "--max-prefetch=8"]
    )
    eng.configure({"UCI_ShowWDL": True})
    has_cal = "WDLCalibrationElo" in eng.options
    print(f"lc0 ready ({len(recs)} positions, nodes={NODES}, calibration={has_cal})", flush=True)

    # Pass 1: raw WDL (zero per-move setoption calls)
    if has_cal:
        eng.configure({"WDLCalibrationElo": 0})
        eng.protocol.send_line("ucinewgame")
    t0 = time.time()
    results: dict[tuple[str, int], dict] = {}
    for i, r in enumerate(recs):
        key = (r["game_id"], r["ply"])
        w, d, l = eval_wdl(eng, chess.Board(r["fen"]))
        results[key] = {
            "game_id": r["game_id"],
            "ply": r["ply"],
            "lc0_w": w,
            "lc0_d": d,
            "lc0_l": l,
            "sharp_lc0": jk_sharpness(w, l),
        }
        if (i + 1) % 400 == 0:
            el = time.time() - t0
            print(f"pass1 (raw) {i + 1}/{len(recs)}  {(i + 1) / el:.1f} pos/s", flush=True)
    print(f"pass1 done in {(time.time() - t0) / 60:.1f} min", flush=True)

    # Pass 2: rating-calibrated WDL grouped by 50-Elo bucket
    if has_cal:
        t1 = time.time()
        cur_bucket = None
        for i, r in enumerate(sorted(recs, key=elo_bucket)):
            b = elo_bucket(r)
            if b != cur_bucket:
                eng.configure({"WDLCalibrationElo": b, "Contempt": 0})
                eng.protocol.send_line("ucinewgame")
                cur_bucket = b
            key = (r["game_id"], r["ply"])
            w, d, l = eval_wdl(eng, chess.Board(r["fen"]))
            results[key].update(
                lc0cal_w=w,
                lc0cal_d=d,
                lc0cal_l=l,
                sharp_lc0cal=jk_sharpness(w, l),
            )
            if (i + 1) % 400 == 0:
                el = time.time() - t1
                print(f"pass2 (cal) {i + 1}/{len(recs)}  {(i + 1) / el:.1f} pos/s", flush=True)
        print(f"pass2 done in {(time.time() - t1) / 60:.1f} min", flush=True)

    eng.quit()
    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(results[(r["game_id"], r["ply"])]) + "\n")
    print(f"wrote {len(results)} records to {args.out}", flush=True)


if __name__ == "__main__":
    main()
