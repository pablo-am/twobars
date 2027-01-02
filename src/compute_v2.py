"""Stage 2 Compute Pipeline: Maia-3 (23M & 5M, 8-ply history) + Stockfish 19 (300k MultiPV=8 + 50k aux).

Two-phase architecture for maximum throughput and zero wasted work:
  Phase A (MPS/GPU or CPU batched): Runs Maia-3 23M and Maia-3 5M with true 8-ply board history
    across all positions (~10–15 seconds total on Apple Silicon MPS!).
  Phase B (10 CPU workers, resumable): Runs Stockfish 19 (300k MultiPV=8 + 50k aux covering 98%
    Maia-3 23M mass and 96% Maia-3 5M mass) with full move history (`moves_before`), streaming
    results to `data/v2_metrics.jsonl` so interrupted runs resume cleanly.

Usage:
  .venv/bin/python src/compute_v2.py data/v2_positions.jsonl data/v2_metrics.jsonl --workers 10
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from collections import deque
from multiprocessing import Pool

import chess
import chess.engine
import torch

warnings.filterwarnings("ignore")

MAIA3_REPO = os.environ.get("MAIA3_REPO", "")
if MAIA3_REPO and os.path.isdir(MAIA3_REPO) and MAIA3_REPO not in sys.path:
    sys.path.insert(0, MAIA3_REPO)

from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board  # noqa: E402
from maia3.model_registry import resolve_checkpoint_path  # noqa: E402
from maia3.uci import load_model, parse_args  # noqa: E402
from maia3.utils import get_all_possible_moves, mirror_move  # noqa: E402

STOCKFISH = os.environ.get("STOCKFISH", "stockfish")
NODES_MAIN = 300_000
NODES_AUX = 50_000
MULTIPV = 8
BLUNDER = 10.0

_sf_engine = None


def _init_sf():
    global _sf_engine
    _sf_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    _sf_engine.configure({"Threads": 1, "Hash": 64})


def _win_pct(score: chess.engine.Score) -> float:
    if score.is_mate():
        return 100.0 if score.mate() > 0 else 0.0
    cp = max(-1000, min(1000, score.score()))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


class _TokCfg:
    history = 8
    include_time_info = False


@torch.no_grad()
def run_maia3_all(
    positions: list[dict],
    model_name: str,
    device: str,
    batch_size: int = 64,
    keep_mass: float = 0.985,
    min_p: float = 0.004,
) -> tuple[list[dict[str, float]], list[list[float]], list[float]]:
    all_moves = get_all_possible_moves()
    all_moves_dict = {m: i for i, m in enumerate(all_moves)}
    idx_to_move = {i: m for m, i in all_moves_dict.items()}

    cfg = parse_args(["--model", model_name, "--device", device])
    cfg.checkpoint_path = resolve_checkpoint_path(cfg.model_spec)
    model = load_model(cfg)

    n = len(positions)
    probs_out: list[dict[str, float]] = []
    wdl_out: list[list[float]] = []
    ponder_out: list[float] = []

    t0 = time.time()
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch_pos = positions[start:end]
        toks_list = []
        masks_list = []
        turns = []
        self_elos = []
        oppo_elos = []

        for p in batch_pos:
            b = chess.Board()
            hist = deque(maxlen=8)
            hist.append(tokenize_board(b))
            for u in p["moves_before"]:
                b.push(chess.Move.from_uci(u))
                hist.append(tokenize_board(b))
            toks_list.append(get_historical_tokens(hist, _TokCfg, 0.0, 0.0, 0.0, 0.0))
            masks_list.append(get_legal_moves_mask(b, all_moves_dict))
            turns.append(b.turn)
            self_elos.append(int(p["mover_elo"]))
            oppo_elos.append(int(p["opp_elo"]))

        bx = torch.stack(toks_list).to(device)
        bm = torch.stack(masks_list).to(device)
        se = torch.tensor(self_elos, dtype=torch.long, device=device)
        oe = torch.tensor(oppo_elos, dtype=torch.long, device=device)

        logits_move, logits_value, logits_ponder = model(bx, se, oe)
        logits = logits_move.float().masked_fill(~bm, float("-inf"))
        probs = torch.softmax(logits, dim=-1).cpu()
        # Value logits order in Maia-3: [loss, draw, win] -> store [win, draw, loss]
        wdl_probs = torch.softmax(logits_value.float(), dim=-1).cpu()
        ponders = logits_ponder.float().cpu()

        for j in range(end - start):
            turn = turns[j]
            mask_j = masks_list[j]
            legal_indices = torch.nonzero(mask_j, as_tuple=False).squeeze(-1).tolist()
            p_row = probs[j]
            played_u = batch_pos[j]["played"]

            full_d = {}
            for m_idx in legal_indices:
                u = idx_to_move[m_idx]
                if turn == chess.BLACK:
                    u = mirror_move(u)
                full_d[u] = float(p_row[m_idx].item())

            # Keep top moves up to keep_mass (and always keep the played move + top 12)
            sorted_mvs = sorted(full_d.items(), key=lambda kv: -kv[1])
            kept = {}
            cum = 0.0
            for rank, (u, pr) in enumerate(sorted_mvs):
                if rank < 12 or (cum < keep_mass and pr >= min_p):
                    kept[u] = round(pr, 5)
                cum += pr
            if played_u in full_d and played_u not in kept:
                kept[played_u] = round(full_d[played_u], 5)

            probs_out.append(kept)
            l_p, d_p, w_p = wdl_probs[j].tolist()
            wdl_out.append([round(w_p, 4), round(d_p, 4), round(l_p, 4)])
            ponder_out.append(round(float(ponders[j].item()), 4))

    print(f"Maia-3 ({model_name}) inference on {n:,} positions finished in {time.time() - t0:.1f}s ({device})", flush=True)
    return probs_out, wdl_out, ponder_out


def _sf_worker(task: dict) -> dict:
    pos = task["pos"]
    p23: dict[str, float] = task["p23"]
    p5: dict[str, float] = task["p5"]

    board = chess.Board()
    for u in pos["moves_before"]:
        board.push(chess.Move.from_uci(u))
    mover = board.turn
    legal = list(board.legal_moves)
    n_legal = len(legal)
    mpv = min(MULTIPV, max(1, n_legal))

    t0 = time.time()
    with _sf_engine.analysis(board, chess.engine.Limit(nodes=NODES_MAIN), multipv=mpv) as an:
        for _ in an:
            pass
        lines = [i for i in an.multipv if "pv" in i and i["pv"]]
    ms_main = (time.time() - t0) * 1000.0

    lines.sort(key=lambda i: -_win_pct(i["score"].pov(mover)))
    wp_best = _win_pct(lines[0]["score"].pov(mover))
    sf_best = lines[0]["pv"][0].uci()
    sf_depth = int(lines[0].get("depth", 0))

    losses: dict[str, float] = {}
    for ln in lines:
        u = ln["pv"][0].uci()
        losses[u] = max(0.0, wp_best - _win_pct(ln["score"].pov(mover)))

    sorted_l = sorted(losses.values())
    tail_loss = sorted_l[-1] if n_legal > len(losses) else 0.0
    margin5 = sum(1 for v in sorted_l if v < 5.0)

    # Evaluate union of top Maia-3 23M (98% / p>=0.005) and 5M (96% / p>=0.010) moves + played move
    need = set()
    for pmap, mass_lim, min_p in ((p23, 0.98, 0.005), (p5, 0.96, 0.010)):
        cum = 0.0
        for u, pr in sorted(pmap.items(), key=lambda kv: -kv[1]):
            if cum >= mass_lim or pr < min_p:
                break
            cum += pr
            if u not in losses:
                need.add(u)
    played_u = pos["played"]
    if played_u not in losses:
        need.add(played_u)

    for u in need:
        try:
            mv = chess.Move.from_uci(u)
            board.push(mv)
            try:
                if board.is_checkmate():
                    w_mv = 100.0
                elif board.is_game_over(claim_draw=True):
                    w_mv = 50.0
                else:
                    info = _sf_engine.analyse(board, chess.engine.Limit(nodes=NODES_AUX))
                    w_mv = _win_pct(info["score"].pov(mover))
                losses[u] = max(0.0, wp_best - w_mv)
            finally:
                board.pop()
        except Exception:
            pass

    def _pack(pmap: dict[str, float], mass_lim: float, min_p: float):
        cands = []
        cum = 0.0
        for u, pr in sorted(pmap.items(), key=lambda kv: -kv[1]):
            if u in losses and (cum < mass_lim and pr >= min_p or len(cands) < 8):
                cands.append([u, round(pr, 5), round(losses[u], 3)])
                cum += pr
        p_tail = max(0.0, 1.0 - cum)
        bm = sum(pr for _, pr, ls in cands if ls >= BLUNDER) + (p_tail if tail_loss >= BLUNDER else 0.0)
        el = sum(pr * ls for _, pr, ls in cands) + p_tail * tail_loss
        top_mv = max(pmap, key=pmap.get) if pmap else ""
        return cands, round(p_tail, 5), round(bm, 5), round(el, 4), (1 if top_mv == played_u else 0), round(pmap.get(played_u, 0.0), 5)

    c23, pt23, bm23, el23, hit23, pp23 = _pack(p23, 0.96, 0.010)
    c5, pt5, bm5, el5, hit5, pp5 = _pack(p5, 0.96, 0.010)

    out = {k: v for k, v in pos.items() if k != "moves_before"}
    out.update(
        {
            "sf_wp_best": round(wp_best, 3),
            "sf_best": sf_best,
            "sf_depth": sf_depth,
            "n_legal": n_legal,
            "margin5": margin5,
            "n_aux": len(need),
            "tail_loss": round(tail_loss, 3),
            "played_loss_sf": round(losses.get(played_u, tail_loss), 3),
            "ms_main": round(ms_main, 1),
            "m3_wdl": task["wdl23"],
            "m3_ponder": task["ponder23"],
            # Maia-3 23M (primary)
            "cands_23m": c23,
            "p_tail_23m": pt23,
            "bm_23m": bm23,
            "el_23m": el23,
            "top1_23m": hit23,
            "played_p_23m": pp23,
            # Maia-3 5M (lightweight comparison)
            "cands_5m": c5,
            "p_tail_5m": pt5,
            "bm_5m": bm5,
            "el_5m": el5,
            "top1_5m": hit5,
            "played_p_5m": pp5,
        }
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("positions")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    all_pos = [json.loads(line) for line in open(args.positions)]
    done_keys = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done_keys.add((r["game_id"], r["ply"]))
                except Exception:
                    pass
    todo = [p for p in all_pos if (p["game_id"], p["ply"]) not in done_keys]
    print(f"Total={len(all_pos):,}, already_done={len(done_keys):,}, remaining={len(todo):,}", flush=True)
    if not todo:
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    p23_list, wdl23_list, ponder23_list = run_maia3_all(todo, "maia3-23m", device, keep_mass=0.985, min_p=0.004)
    p5_list, _, _ = run_maia3_all(todo, "maia3-5m", device, keep_mass=0.975, min_p=0.008)

    tasks = [
        {"pos": p, "p23": p23, "p5": p5, "wdl23": wdl, "ponder23": pond}
        for p, p23, p5, wdl, pond in zip(todo, p23_list, p5_list, wdl23_list, ponder23_list)
    ]

    t0 = time.time()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = 0
    with open(args.out, "a") as out_f, Pool(args.workers, initializer=_init_sf) as pool:
        for res in pool.imap_unordered(_sf_worker, tasks, chunksize=4):
            out_f.write(json.dumps(res) + "\n")
            done += 1
            if done % 250 == 0 or done == len(tasks):
                out_f.flush()
                el = time.time() - t0
                rate = done / max(0.1, el)
                eta = (len(tasks) - done) / max(0.01, rate)
                print(
                    f"  SF+Maia3 progress: {done:,}/{len(tasks):,} ({done/len(tasks)*100:.1f}%) | "
                    f"{rate:.1f} pos/s | elapsed={el/60:.1f}m | ETA={eta/60:.1f}m",
                    flush=True,
                )


if __name__ == "__main__":
    main()
