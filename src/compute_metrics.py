"""Compute candidate sharpness / difficulty indicators for sampled positions.

For each sampled position (side to move = "mover") we run:
  * Stockfish MultiPV analysis (fixed node budget) -> move landscape, WDL, depth history
  * Maia-2 (rating-conditioned human move & value model) -> P(move | pos, ratings), human win%
  * extra Stockfish evals for likely human moves not in the MultiPV set

The same analysis is repeated one and two plies further along Stockfish's main
line, so we get the opponent's burden (ply 1) and the mover's next burden
(ply 2) -> "tightrope" and asymmetry indicators.

Label (ground truth): how much win% the human actually lost with the move played.

Usage:
  python src/compute_metrics.py data/pilot_positions.jsonl data/metrics.jsonl --workers 8
"""
from __future__ import annotations

import argparse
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
NODES_MAIN = int(os.environ.get("NODES_MAIN", 250_000))
NODES_PV = int(os.environ.get("NODES_PV", 120_000))
NODES_AUX = int(os.environ.get("NODES_AUX", 50_000))
BLUNDER = 10.0  # win% points
MISTAKE = 5.0
MAIA_MASS = 0.92  # evaluate human candidate moves until this much Maia probability is covered
MAIA_MIN_P = 0.02

_engine = None
_maia = {}
_prep = None


# ----------------------------------------------------------------------------- helpers
def win_pct(score: chess.engine.Score) -> float:
    """Lichess win% (0..100) for the side the score is relative to."""
    if score.is_mate():
        m = score.mate()
        return 100.0 if m > 0 else 0.0
    cp = max(-1000, min(1000, score.score()))
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def jk_sharpness(w: float, l: float) -> float:
    """jk_182's WDL sharpness: (2 / (ln(1/W-1) + ln(1/L-1)))^2, W/L as probabilities (unclipped)."""
    w = min(max(w, 1e-4), 1 - 1e-4)
    l = min(max(l, 1e-4), 1 - 1e-4)
    denom = math.log(1 / w - 1) + math.log(1 / l - 1)
    if denom <= 1e-4:
        return 1e8
    return (2 / denom) ** 2


def fragility(board: chess.Board) -> float:
    """Approximation of Barthelemy's fragility score: sum of betweenness centrality
    (in the piece interaction graph) of pieces currently attacked by the opponent."""
    import networkx as nx

    g = nx.DiGraph()
    pieces = board.piece_map()
    g.add_nodes_from(pieces)
    attacked = set()
    for s, p in pieces.items():
        for t in board.attacks(s):
            if t in pieces:
                g.add_edge(s, t)
                if pieces[t].color != p.color:
                    attacked.add(t)
    if g.number_of_edges() == 0:
        return 0.0
    bc = nx.betweenness_centrality(g, normalized=True)
    return float(sum(bc[s] for s in attacked))


# ----------------------------------------------------------------------------- worker setup
def init_worker():
    global _engine, _prep
    import torch

    torch.set_num_threads(1)
    from maia2 import inference, model

    _engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    _engine.configure({"Threads": 1, "Hash": 64, "UCI_ShowWDL": True})
    for t in ("blitz", "rapid"):
        _maia[t] = model.from_pretrained(type=t, device="cpu", save_root=MAIA_DIR)
    _prep = inference.prepare()


def maia_infer(fen: str, elo_self: int, elo_oppo: int, tc: str, mover: chess.Color) -> tuple[dict[str, float], float]:
    from maia2 import inference

    m = _maia["blitz" if tc == "blitz" else "rapid"]
    probs, wp_white = inference.inference_each(m, _prep, fen, elo_self, elo_oppo)
    # Maia-2 outputs win probability from White's perspective
    wp_mover = (float(wp_white) if mover == chess.WHITE else (1.0 - float(wp_white))) * 100.0
    return probs, wp_mover


def aux_win(board: chess.Board, move: chess.Move) -> float:
    """Win% for the side to move in `board` after playing `move` (short search)."""
    mover = board.turn
    board.push(move)
    try:
        if board.is_checkmate():
            return 100.0
        if board.is_game_over():
            return 50.0
        info = _engine.analyse(board, chess.engine.Limit(nodes=NODES_AUX))
        return win_pct(info["score"].pov(mover))
    finally:
        board.pop()


def analyze(
    board: chess.Board,
    elo_self: int,
    elo_oppo: int,
    tc: str,
    nodes_main: int = NODES_MAIN,
    played: str | None = None,
) -> dict:
    mover = board.turn
    legal = list(board.legal_moves)
    n_legal = len(legal)
    multipv = min(MULTIPV, n_legal)

    depth_hist = []  # (depth, best_move, wp)
    with _engine.analysis(board, chess.engine.Limit(nodes=nodes_main), multipv=multipv) as an:
        for info in an:
            if info.get("multipv", 1) == 1 and "pv" in info and "depth" in info and "score" in info:
                depth_hist.append((info["depth"], info["pv"][0].uci(), win_pct(info["score"].pov(mover))))
        lines = [i for i in an.multipv if "pv" in i and i["pv"]]

    lines.sort(key=lambda i: -win_pct(i["score"].pov(mover)))
    losses: dict[str, float] = {}
    wp_best = win_pct(lines[0]["score"].pov(mover))
    for i in lines:
        losses[i["pv"][0].uci()] = max(0.0, wp_best - win_pct(i["score"].pov(mover)))
    best = lines[0]["pv"][0].uci()
    pv = [m.uci() for m in lines[0]["pv"]]
    sorted_losses = sorted(losses.values())
    tail_loss = sorted_losses[-1] if n_legal > len(losses) else None  # lower bound for unlisted moves

    wdl = lines[0].get("wdl")
    if wdl is not None:
        w, d, l = (x / 1000 for x in wdl.pov(mover))
    else:
        w = d = l = float("nan")

    # Maia candidate moves + human value head (strictly blind to `played`)
    probs, maia_wp = maia_infer(board.fen(), elo_self, elo_oppo, tc, mover)
    need = []
    cum = 0.0
    for mv, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        if cum >= MAIA_MASS or p < MAIA_MIN_P:
            break
        cum += p
        if mv not in losses:
            need.append(mv)
    for mv in need:
        try:
            losses[mv] = max(0.0, wp_best - aux_win(board, chess.Move.from_uci(mv)))
        except Exception:
            pass

    def loss_of(mv: str) -> float:
        if mv in losses:
            return losses[mv]
        return tail_loss if tail_loss is not None else 0.0

    tot = sum(probs.values()) or 1.0
    exp_loss = sum((p / tot) * loss_of(mv) for mv, p in probs.items())
    blunder_mass = sum((p / tot) for mv, p in probs.items() if loss_of(mv) >= BLUNDER)
    mistake_mass = sum((p / tot) for mv, p in probs.items() if loss_of(mv) >= MISTAKE)
    maia_entropy = -sum((p / tot) * math.log(p / tot) for p in probs.values() if p > 1e-9)
    maia_top = max(probs, key=probs.get) if probs else best
    maia_top_p = probs.get(maia_top, 0.0) / tot

    # Temperature-sharpened Maia distribution above Maia-2's 2000+ Elo clamp
    gamma = 1.0 + max(0.0, (elo_self - 2000.0) / 500.0)
    if gamma > 1.0 and probs:
        w_probs = {mv: (p ** gamma) for mv, p in probs.items()}
        wtot = sum(w_probs.values()) or 1.0
        exp_loss_cal = sum((wp / wtot) * loss_of(mv) for mv, wp in w_probs.items())
        blunder_mass_cal = sum((wp / wtot) for mv, wp in w_probs.items() if loss_of(mv) >= BLUNDER)
    else:
        exp_loss_cal = exp_loss
        blunder_mass_cal = blunder_mass

    played_loss = None
    if played:
        if played in losses:
            played_loss = losses[played]
        else:
            try:
                played_loss = max(0.0, wp_best - aux_win(board, chess.Move.from_uci(played)))
            except Exception:
                played_loss = tail_loss if tail_loss is not None else 0.0

    within5 = sum(1 for v in sorted_losses if v < 5)
    within10 = sum(1 for v in sorted_losses if v < 10)
    gap2 = sorted_losses[1] if len(sorted_losses) > 1 else 0.0

    dh = [x for x in depth_hist if x[0] >= 5]
    changes = sum(1 for a, b in zip(dh, dh[1:]) if a[1] != b[1])
    dh8 = [x[2] for x in depth_hist if x[0] >= 8]
    depth_range = (max(dh8) - min(dh8)) if dh8 else 0.0

    out = {
        "n_legal": n_legal,
        "wp_best": wp_best,
        "maia_wp": maia_wp,
        "human_eval_gap": wp_best - maia_wp,
        "best": best,
        "pv": pv[:6],
        "depth": depth_hist[-1][0] if depth_hist else 0,
        "sf_w": w, "sf_d": d, "sf_l": l,
        "sharp_sf_wdl": jk_sharpness(w, l) if not math.isnan(w) else float("nan"),
        "margin5": within5,
        "margin10": within10,
        "gap2": gap2,
        "only_move": bool(n_legal > 1 and within5 == 1 and gap2 >= 15),
        "maia_p_best": probs.get(best, 0.0),
        "maia_top_p": maia_top_p,
        "maia_top_loss": loss_of(maia_top),
        "maia_entropy": maia_entropy,
        "exp_loss": exp_loss,
        "blunder_mass": blunder_mass,
        "exp_loss_cal": exp_loss_cal,
        "blunder_mass_cal": blunder_mass_cal,
        "mistake_mass": mistake_mass,
        "depth_changes": changes,
        "depth_wp_range": depth_range,
        "fragility": fragility(board),
    }
    if played:
        out["played_loss"] = played_loss
        out["played_maia_p"] = probs.get(played, 0.0)
    return out


PV_KEYS = (
    "wp_best",
    "maia_wp",
    "human_eval_gap",
    "maia_entropy",
    "exp_loss",
    "blunder_mass",
    "mistake_mass",
    "margin5",
    "gap2",
    "only_move",
    "maia_p_best",
    "n_legal",
)


def process_p0_only(rec: dict) -> dict:
    board = chess.Board(rec["fen"])
    a0 = analyze(board, rec["mover_elo"], rec["opp_elo"], rec["tc"], nodes_main=NODES_MAIN, played=rec["played"])
    return {f"p0_{k}": v for k, v in a0.items()}


def process(rec: dict) -> dict:
    try:
        t0 = time.time()
        board = chess.Board(rec["fen"])
        me, opp, tc = rec["mover_elo"], rec["opp_elo"], rec["tc"]
        a0 = analyze(board, me, opp, tc, nodes_main=NODES_MAIN, played=rec["played"])
        res = {**rec, **{f"p0_{k}": v for k, v in a0.items()}}

        # follow Stockfish's main line: opponent's burden (ply 1), mover's next burden (ply 2 if forcing)
        cond_pv2 = os.environ.get("CONDITIONAL_PV2", "0") == "1"
        b = board.copy()
        for ply, (es, eo) in ((1, (opp, me)), (2, (me, opp))):
            if ply == 2 and cond_pv2 and not (a0["maia_top_p"] >= 0.45 or a0["margin5"] <= 1):
                break
            if len(a0["pv"]) < ply:
                break
            b.push(chess.Move.from_uci(a0["pv"][ply - 1]))
            if b.is_game_over():
                break
            a = analyze(b, es, eo, tc, nodes_main=NODES_PV)
            res.update({f"p{ply}_{k}": a[k] for k in PV_KEYS})
        res["secs"] = time.time() - t0
        return res
    except Exception as e:
        return {"game_id": rec.get("game_id"), "ply": rec.get("ply"), "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("positions")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.positions)]
    if args.limit:
        recs = recs[: args.limit]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["game_id"], r["ply"]))
    recs = [r for r in recs if (r["game_id"], r["ply"]) not in done]
    print(f"to process: {len(recs)} (already done: {len(done)})", flush=True)
    if not recs:
        return

    t0 = time.time()
    n = errs = 0
    with Pool(args.workers, initializer=init_worker) as pool, open(args.out, "a") as f:
        for res in pool.imap_unordered(process, recs, chunksize=1):
            n += 1
            if "error" in res:
                errs += 1
                print("ERR", res, file=sys.stderr, flush=True)
                continue
            f.write(json.dumps(res) + "\n")
            f.flush()
            if n % 200 == 0:
                el = time.time() - t0
                print(
                    f"{n}/{len(recs)}  {n / el:.2f} pos/s  eta {(len(recs) - n) / (n / el) / 60:.1f} min  errors={errs}",
                    flush=True,
                )
    print(f"done {n} in {(time.time() - t0) / 60:.1f} min, errors={errs}", flush=True)


if __name__ == "__main__":
    main()
