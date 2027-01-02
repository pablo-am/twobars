"""Compute Stockfish MultiPV + Maia-2 candidate distributions for the calibration,
depth-ablation, and clock-pressure benchmark.

For every position in `data/calibration_positions.jsonl`:
  * Reconstructs the board with full move history (`moves_before`) for repetition awareness.
  * Runs Stockfish 19 MultiPV=8 at 300k nodes + auxiliary evals covering 98% Maia mass (`p >= 0.005`).
  * Saves the compact `(move, p_maia, loss_sf)` candidate list + `p_tail` + `tail_loss`,
    enabling fast out-of-fold fitting of any Boltzmann tilt, eval-regime, or clock calibration model.

For a stratified depth-ablation subset (20 per tier x regime = up to 420 positions):
  * Benchmarks 3 live-app engine budgets (`150k`, `300k`, `500k` nodes) with exact wall-clock latency
    against both independent Lichess server `[%eval]` (`li_d0`) and a decoupled 1M-node SF reference.

Usage:
  .venv/bin/python src/compute_calibration_data.py data/calibration_positions.jsonl data/calibration_metrics.jsonl --workers 8
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool

import chess
import chess.engine

warnings.filterwarnings("ignore")

STOCKFISH = os.environ.get("STOCKFISH", "stockfish")
MAIA_DIR = os.environ.get("MAIA_DIR", os.path.join(os.path.dirname(__file__), "..", "models", "maia2"))
MULTIPV = 8
BLUNDER = 10.0
MISTAKE = 5.0

# Benchmarked engine/truncation presets: (nodes_main, nodes_aux, maia_mass, maia_min_p)
PRESETS = {
    "150k": (150_000, 40_000, 0.90, 0.025),
    "300k": (300_000, 50_000, 0.96, 0.010),
    "500k": (500_000, 80_000, 0.98, 0.005),
}
# Default full-dataset config uses 300k main + high 98% tail coverage
DEFAULT_CFG = (300_000, 50_000, 0.98, 0.005)
GT_NODES = 1_000_000

_engine = None
_maia = {}
_prep = None


def win_pct(score: chess.engine.Score) -> float:
    if score.is_mate():
        return 100.0 if score.mate() > 0 else 0.0
    cp = max(-1000, min(1000, score.score()))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def init_worker():
    global _engine, _prep
    import torch

    torch.set_num_threads(1)
    from maia2 import inference, model

    _engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    _engine.configure({"Threads": 1, "Hash": 64})
    for t in ("blitz", "rapid"):
        _maia[t] = model.from_pretrained(type=t, device="cpu", save_root=MAIA_DIR)
    _prep = inference.prepare()


def build_board(moves_before: list[str], fallback_fen: str) -> chess.Board:
    if moves_before:
        b = chess.Board()
        for u in moves_before:
            b.push(chess.Move.from_uci(u))
        return b
    return chess.Board(fallback_fen)


def aux_win(board: chess.Board, move: chess.Move, nodes_aux: int) -> float:
    mover = board.turn
    board.push(move)
    try:
        if board.is_checkmate():
            return 100.0
        if board.is_game_over(claim_draw=True):
            return 50.0
        info = _engine.analyse(board, chess.engine.Limit(nodes=nodes_aux))
        return win_pct(info["score"].pov(mover))
    finally:
        board.pop()


def run_preset(
    board: chess.Board,
    probs: dict[str, float],
    nodes_main: int,
    nodes_aux: int,
    maia_mass: float,
    maia_min_p: float,
    clear_hash: bool = False,
) -> dict:
    if clear_hash:
        _engine.configure({"Clear Hash": None})
    t0 = time.perf_counter()
    mover = board.turn
    legal = list(board.legal_moves)
    n_legal = len(legal)
    mpv = min(MULTIPV, max(1, n_legal))

    with _engine.analysis(board, chess.engine.Limit(nodes=nodes_main), multipv=mpv) as an:
        depth = 0
        for info in an:
            if info.get("multipv", 1) == 1 and "depth" in info:
                depth = info["depth"]
        lines = [i for i in an.multipv if "pv" in i and i["pv"]]

    lines.sort(key=lambda i: -win_pct(i["score"].pov(mover)))
    wp_best = win_pct(lines[0]["score"].pov(mover))
    best_uci = lines[0]["pv"][0].uci()
    losses: dict[str, float] = {}
    for i in lines:
        losses[i["pv"][0].uci()] = max(0.0, wp_best - win_pct(i["score"].pov(mover)))
    sorted_losses = sorted(losses.values())
    tail_loss = sorted_losses[-1] if n_legal > len(losses) else 0.0
    margin5 = sum(1 for v in sorted_losses if v < 5.0)

    need = []
    cum = 0.0
    for mv, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        if cum >= maia_mass or p < maia_min_p:
            break
        cum += p
        if mv not in losses:
            need.append(mv)
    for mv in need:
        try:
            losses[mv] = max(0.0, wp_best - aux_win(board, chess.Move.from_uci(mv), nodes_aux))
        except Exception:
            pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    def loss_of(mv: str) -> float:
        return losses[mv] if mv in losses else tail_loss

    bm = sum(p for mv, p in probs.items() if loss_of(mv) >= BLUNDER)
    mm = sum(p for mv, p in probs.items() if loss_of(mv) >= MISTAKE)
    el = sum(p * loss_of(mv) for mv, p in probs.items())
    p_tail = sum(p for mv, p in probs.items() if mv not in losses)
    bm_upper = bm + (p_tail if tail_loss < BLUNDER else 0.0)

    cands = [
        [mv, round(p, 5), round(losses[mv], 3)]
        for mv, p in sorted(probs.items(), key=lambda kv: -kv[1])
        if mv in losses and p > 0.0
    ]

    return {
        "wp_best": round(wp_best, 3),
        "best": best_uci,
        "depth": depth,
        "n_legal": n_legal,
        "margin5": margin5,
        "n_aux": len(need),
        "tail_loss": round(tail_loss, 3),
        "p_tail": round(p_tail, 5),
        "blunder_mass": round(bm, 5),
        "blunder_mass_upper": round(bm_upper, 5),
        "mistake_mass": round(mm, 5),
        "exp_loss": round(el, 4),
        "ms": round(elapsed_ms, 1),
        "cands": cands,
        "_losses": losses,
    }


def process(task: dict) -> dict:
    try:
        from maia2 import inference

        rec = task["rec"]
        do_ablation = task["ablation"]
        board = build_board(rec.get("moves_before", []), rec["fen"])
        mover = board.turn
        m = _maia["blitz" if rec["tc"] == "blitz" else "rapid"]
        raw_probs, wp_white = inference.inference_each(m, _prep, board.fen(), rec["mover_elo"], rec["opp_elo"])
        tot = sum(raw_probs.values()) or 1.0
        probs = {k: v / tot for k, v in raw_probs.items()}
        maia_wp = (float(wp_white) if mover == chess.WHITE else (1.0 - float(wp_white))) * 100.0

        main_res = run_preset(board, probs, *DEFAULT_CFG, clear_hash=False)
        losses = main_res.pop("_losses")

        played = rec["played"]
        if played in losses:
            played_loss = losses[played]
        else:
            played_loss = max(0.0, main_res["wp_best"] - aux_win(board, chess.Move.from_uci(played), DEFAULT_CFG[1]))

        out = {k: v for k, v in rec.items() if k != "moves_before"}
        out.update(
            {
                "maia_wp": round(maia_wp, 3),
                "sf_wp_best": main_res["wp_best"],
                "sf_best": main_res["best"],
                "sf_depth": main_res["depth"],
                "n_legal": main_res["n_legal"],
                "margin5": main_res["margin5"],
                "n_aux": main_res["n_aux"],
                "tail_loss": main_res["tail_loss"],
                "p_tail": main_res["p_tail"],
                "blunder_mass": main_res["blunder_mass"],
                "blunder_mass_upper": main_res["blunder_mass_upper"],
                "mistake_mass": main_res["mistake_mass"],
                "exp_loss": main_res["exp_loss"],
                "played_loss_sf": round(played_loss, 3),
                "played_maia_p": round(probs.get(played, 0.0), 5),
                "ms_main": main_res["ms"],
                "cands": main_res["cands"],
            }
        )

        if do_ablation:
            ab = {}
            for pname in ("150k", "300k", "500k"):
                pr = run_preset(board, probs, *PRESETS[pname], clear_hash=True)
                ab[pname] = {
                    "depth": pr["depth"],
                    "ms": pr["ms"],
                    "n_aux": pr["n_aux"],
                    "bm": pr["blunder_mass"],
                    "el": pr["exp_loss"],
                    "wp_best": pr["wp_best"],
                    "p_tail": pr["p_tail"],
                }
            # Decoupled deep ground truth: 1M-node single-PV search before and after played move
            _engine.configure({"Clear Hash": None})
            info_b = _engine.analyse(board, chess.engine.Limit(nodes=GT_NODES))
            wp_gt_best = win_pct(info_b["score"].pov(mover))
            gt_depth = info_b.get("depth", 0)
            wp_gt_played = aux_win(board, chess.Move.from_uci(played), GT_NODES // 2)
            out["ablation"] = ab
            out["gt_depth"] = gt_depth
            out["gt_wp_best"] = round(wp_gt_best, 3)
            out["gt_played_loss"] = round(max(0.0, wp_gt_best - wp_gt_played), 3)

        return out
    except Exception as e:
        return {"game_id": task["rec"].get("game_id"), "ply": task["rec"].get("ply"), "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("positions")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ablation-per-cell", type=int, default=20)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.positions)]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["game_id"], r["ply"]))

    # Select stratified ablation keys deterministically across (tier, regime) in main cohort
    ab_counts = collections.defaultdict(int)
    ab_keys = set()
    for r in recs:
        if r.get("cohort") == "main":
            k = (r["tier"], r["regime"])
            if ab_counts[k] < args.ablation_per_cell:
                ab_keys.add((r["game_id"], r["ply"]))
                ab_counts[k] += 1

    tasks = [
        {"rec": r, "ablation": (r["game_id"], r["ply"]) in ab_keys}
        for r in recs
        if (r["game_id"], r["ply"]) not in done
    ]
    print(
        f"To process: {len(tasks)} (already done: {len(done)}, depth-ablation subset: {sum(t['ablation'] for t in tasks)})",
        flush=True,
    )
    if not tasks:
        return

    t0 = time.time()
    n = errs = 0
    with Pool(args.workers, initializer=init_worker) as pool, open(args.out, "a") as f:
        for res in pool.imap_unordered(process, tasks, chunksize=1):
            n += 1
            if "error" in res:
                errs += 1
                print("ERR", res, file=sys.stderr, flush=True)
                continue
            f.write(json.dumps(res) + "\n")
            f.flush()
            if n % 250 == 0 or n == len(tasks):
                el = time.time() - t0
                rate = n / max(el, 1e-6)
                print(f"{n}/{len(tasks)}  {rate:.2f} pos/s  eta {(len(tasks) - n) / rate / 60:.1f} min  errs={errs}", flush=True)
    print(f"Done {n} in {(time.time() - t0) / 60:.1f} min, errs={errs}", flush=True)


if __name__ == "__main__":
    main()
