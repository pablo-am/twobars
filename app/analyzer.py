"""Multi-rating game analyzer combining Stockfish 19 MultiPV and Maia-3 (8-ply history).

Given a PGN string, analyzes every ply in parallel across worker processes and returns:
  * Standard Stockfish evaluation (centipawns/mate + White win%) with full move history
    (so threefold repetitions and 50-move draws are evaluated accurately)
  * Minimalist Eval + Miss % (`mover_blunder_chance` = calibrated Maia-3 P(win% drop >= 10%))
    and expected win% loss (`mover_exp_loss` / `typical_eval`)
  * Precomputed across 8 rating lenses (`game`, `600`, `900`, `1200`, `1500`, `1800`, `2100`, `2400`)
    in a single batched Maia-3 forward pass for instant UI switching
  * Top candidate moves with human likelihood (Maia-3) vs. engine win% drop
"""
from __future__ import annotations

import io
import math
import os
import threading
import time
import warnings
from collections import deque
from multiprocessing import Pool

import chess
import chess.engine
import chess.pgn

warnings.filterwarnings("ignore")

STOCKFISH = os.environ.get("STOCKFISH", "stockfish")
MAIA3_MODEL = os.environ.get("APP_MAIA3_MODEL", "maia3-23m")

NODES_MAIN = int(os.environ.get("APP_NODES_MAIN", 300_000))
NODES_AUX = int(os.environ.get("APP_NODES_AUX", 50_000))
NODES_CHILD_MAIN = int(os.environ.get("APP_NODES_CHILD_MAIN", 300_000))
NODES_CHILD_AUX = int(os.environ.get("APP_NODES_CHILD_AUX", 70_000))
MAIA_MASS = float(os.environ.get("APP_MAIA_MASS", 0.96))
MAIA_MIN_P = float(os.environ.get("APP_MAIA_MIN_P", 0.010))
MULTIPV_MAIN = 8
MULTIPV_CHILD = 6
MAX_PLIES = int(os.environ.get("APP_MAX_PLIES", 300))

BLUNDER = 10.0
LENSES = ("game", "600", "900", "1200", "1500", "1800", "2100", "2400")

# Stage 2 monotonic calibration constants (from src/fit_v2.py on n=7,314 active unique players,
# validated on strictly untouched n=2,036 held-out test set vs. independent Lichess [%eval]:
# Held-out ROC-AUC = 0.8708 [0.8518-0.8878], Brier = 0.1019, Early-Opening ply 0-11 AUC = 0.9234).
CAL_INTERCEPT = -2.549240
CAL_W_LOGIT_BM = 0.438590
CAL_W_LOG_EL = 0.845219
CAL_W_ELO_SCALED = -0.025801
CAL_W_ELO_HI = -0.407099
CAL_W_WP_WIN = -0.564292
CAL_W_WP_WIN_MID = 0.329656
CAL_W_WP_DEF = 0.085561
CAL_W_WP_DEF_MID = 0.178180
CAL_W_BLITZ = 0.104919

_engine = None
_maia3_model = None
_maia3_cfg = None
_all_moves_dict = None
_idx_to_move = None


def win_pct(score: chess.engine.Score) -> float:
    if score.is_mate():
        return 100.0 if score.mate() > 0 else 0.0
    cp = max(-1000, min(1000, score.score()))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def format_eval_white(score_white: chess.engine.Score) -> tuple[str, int | None]:
    if score_white.is_mate():
        m = score_white.mate()
        if m == 0:
            return "#", None
        return (f"+M{m}" if m > 0 else f"-M{abs(m)}"), (10000 if m > 0 else -10000)
    cp = score_white.score()
    if cp == 0:
        return "0.00", 0
    return f"{cp / 100.0:+.2f}", cp


def eval_str_from_wp_white(wp_white: float) -> str:
    """Inverse of the Lichess win% curve -> approximate eval string (White's POV)."""
    w = min(99.5, max(0.5, wp_white))
    cp = -math.log(100.0 / w - 1.0) / 0.00368208
    if abs(cp) < 0.5:
        return "0.00"
    return f"{cp / 100.0:+.2f}"


def move_accuracy_lichess(loss_wp: float) -> float:
    val = 103.1668 * math.exp(-0.04354 * max(0.0, loss_wp)) - 3.1669
    return max(0.0, min(100.0, val))


def tc_category(tc: str) -> str:
    if tc and "+" in tc:
        try:
            base, inc = (int(x) for x in tc.split("+"))
            if base + 40 * inc < 480:
                return "blitz"
        except ValueError:
            pass
    return "rapid"


def _ensure_maia3_cached() -> str:
    """Resolve/download the Maia-3 checkpoint once in the parent before forking workers."""
    from maia3.model_registry import resolve_checkpoint_path
    from maia3.uci import parse_args

    cfg = parse_args(["--model", MAIA3_MODEL, "--device", "cpu"])
    return resolve_checkpoint_path(cfg.model_spec)


def init_worker(checkpoint_path: str | None = None):
    global _engine, _maia3_model, _maia3_cfg, _all_moves_dict, _idx_to_move
    import torch
    from maia3.model_registry import resolve_checkpoint_path
    from maia3.uci import load_model, parse_args
    from maia3.utils import get_all_possible_moves

    torch.set_num_threads(1)
    _engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    _engine.configure({"Threads": 1, "Hash": 64, "UCI_ShowWDL": True})

    _maia3_cfg = parse_args(["--model", MAIA3_MODEL, "--device", "cpu"])
    _maia3_cfg.checkpoint_path = checkpoint_path or resolve_checkpoint_path(_maia3_cfg.model_spec)
    _maia3_model = load_model(_maia3_cfg)

    all_moves = get_all_possible_moves()
    _all_moves_dict = {m: i for i, m in enumerate(all_moves)}
    _idx_to_move = {i: m for m, i in _all_moves_dict.items()}


def _normalize(probs: dict[str, float]) -> dict[str, float]:
    tot = sum(probs.values()) or 1.0
    return {k: v / tot for k, v in probs.items()}


def calibrate_miss_prob(
    bm_raw: float,
    el_raw: float,
    elo: float,
    wp_best: float,
    tc: str,
    n_legal: int = 20,
) -> float:
    """Monotonic calibrated probability of losing >= 10 win% on this move (Maia-3 23M)."""
    if n_legal <= 1 or wp_best < BLUNDER:
        return 0.0
    p_clip = min(0.995, max(0.005, bm_raw))
    logit_bm = math.log(p_clip / (1.0 - p_clip))
    log_el = math.log1p(min(100.0, max(0.0, el_raw)))

    elo_clamped = min(2800.0, max(600.0, float(elo)))
    elo_scaled = (elo_clamped - 1600.0) / 400.0
    elo_hi = max(0.0, elo_clamped - 2100.0) / 400.0

    wp_win = min(1.0, max(0.0, (wp_best - 50.0) / 40.0))
    wp_win_mid = 4.0 * wp_win * (1.0 - wp_win)
    wp_def = min(1.0, max(0.0, (50.0 - wp_best) / 40.0))
    wp_def_mid = 4.0 * wp_def * (1.0 - wp_def)
    is_blitz = 1.0 if tc == "blitz" else 0.0

    z = (
        CAL_INTERCEPT
        + CAL_W_LOGIT_BM * logit_bm
        + CAL_W_LOG_EL * log_el
        + CAL_W_ELO_SCALED * elo_scaled
        + CAL_W_ELO_HI * elo_hi
        + CAL_W_WP_WIN * wp_win
        + CAL_W_WP_WIN_MID * wp_win_mid
        + CAL_W_WP_DEF * wp_def
        + CAL_W_WP_DEF_MID * wp_def_mid
        + CAL_W_BLITZ * is_blitz
    )
    z = max(-25.0, min(25.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _board_and_history_tokens(initial_fen: str, moves_before: list[str], history_len: int = 8):
    """Replay full move history for Stockfish repetition state and tokenize the last `history_len` boards for Maia-3."""
    from maia3.dataset import tokenize_board

    board = chess.Board(initial_fen)
    n_moves = len(moves_before)
    # Tokenize only the last `history_len` boards (indices [n_moves - history_len + 1 .. n_moves])
    start_tok_idx = max(0, n_moves - history_len + 1)
    hist = deque(maxlen=history_len)
    if start_tok_idx == 0:
        hist.append(tokenize_board(board))
    for step, u in enumerate(moves_before, start=1):
        board.push(chess.Move.from_uci(u))
        if step >= start_tok_idx:
            hist.append(tokenize_board(board))
    return board, hist


def _maia3_lenses(board: chess.Board, hist_deque: deque, game_self_elo: int, game_opp_elo: int) -> dict[str, dict[str, float]]:
    """Run all 8 rating lenses in a single batched Maia-3 forward pass (~70 ms/ply on 1 CPU thread)."""
    import torch
    from maia3.dataset import get_historical_tokens, get_legal_moves_mask
    from maia3.utils import mirror_move

    toks = get_historical_tokens(hist_deque, _maia3_cfg, 0.0, 0.0, 0.0, 0.0)
    mask = get_legal_moves_mask(board, _all_moves_dict)
    legal_indices = torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist()
    is_black = board.turn == chess.BLACK

    bx = toks.unsqueeze(0).repeat(len(LENSES), 1, 1)
    se = torch.tensor([game_self_elo, 600, 900, 1200, 1500, 1800, 2100, 2400], dtype=torch.long)
    oe = torch.tensor([game_opp_elo, 600, 900, 1200, 1500, 1800, 2100, 2400], dtype=torch.long)

    with torch.no_grad():
        logits_move, _, _ = _maia3_model(bx, se, oe)
    logits = logits_move.float().masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs_batch = torch.softmax(logits, dim=-1)

    # Precompute UCI mapping for legal indices once
    legal_ucis = [mirror_move(_idx_to_move[m_idx]) if is_black else _idx_to_move[m_idx] for m_idx in legal_indices]

    out: dict[str, dict[str, float]] = {}
    for row_i, lkey in enumerate(LENSES):
        p_row = probs_batch[row_i]
        d = {u: float(p_row[m_idx].item()) for u, m_idx in zip(legal_ucis, legal_indices)}
        out[lkey] = _normalize(d)
    return out


def _aux_eval(board: chess.Board, move: chess.Move, nodes: int = NODES_AUX) -> tuple[float, str]:
    """Short deterministic search after playing `move`, returning `(win_pct_for_mover, eval_str_white)`."""
    mover = board.turn
    board.push(move)
    try:
        if board.is_checkmate():
            return 100.0, "#"
        if board.is_game_over(claim_draw=True):
            return 50.0, "0.00"
        info = _engine.analyse(board, chess.engine.Limit(nodes=nodes), game=object())
        ev_str, _ = format_eval_white(info["score"].white())
        return win_pct(info["score"].pov(mover)), ev_str
    finally:
        board.pop()


def _format_pv_san(board: chess.Board, pv_moves: list[chess.Move], max_plies: int = 8) -> str:
    """Format a PV move list into Lichess-style SAN continuation text."""
    b = board.copy(stack=False)
    parts: list[str] = []
    for idx, mv in enumerate(pv_moves[:max_plies]):
        if mv not in b.legal_moves:
            break
        san = b.san(mv)
        if b.turn == chess.WHITE:
            parts.append(f"{b.fullmove_number}. {san}")
        elif idx == 0:
            parts.append(f"{b.fullmove_number}... {san}")
        else:
            parts.append(san)
        b.push(mv)
    return " ".join(parts)


def _dedup_multipv_lines(multipv_infos: list[dict], mover: chess.Color) -> list[dict]:
    """Keep one entry per distinct root move, preferring deeper search, sorted best-first."""
    by_move: dict[str, dict] = {}
    for info in multipv_infos:
        pv = info.get("pv")
        if not pv:
            continue
        u = pv[0].uci()
        prev = by_move.get(u)
        if prev is None or info.get("depth", 0) > prev.get("depth", 0):
            by_move[u] = info
    lines = list(by_move.values())
    lines.sort(key=lambda i: -win_pct(i["score"].pov(mover)))
    return lines


def _draw_reason_for_board(board: chess.Board, has_next_played_move: bool = False) -> str | None:
    """OTB-aware Tier 1/2 draw & terminal state detector (mirrors live_engine.js getDrawStatus)."""
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient"
    if board.is_fivefold_repetition():
        return "fivefold"
    if board.is_seventyfive_moves():
        return "seventy_five_move"
    if board.halfmove_clock >= 100:
        return "fifty_move_claimable" if has_next_played_move else "fifty_move"
    if not has_next_played_move and board.is_repetition(3):
        return "threefold"
    return None


def _compute_child_miss_after(
    board: chess.Board,
    hist_deque: deque,
    move: chess.Move,
    white_elo: int,
    black_elo: int,
    tc: str,
    nodes_child_main: int,
    nodes_child_aux: int,
) -> dict[str, float | None]:
    """Compute opponent's calibrated MISS probability across all 8 lenses after `move`."""
    from maia3.dataset import tokenize_board

    board.push(move)
    try:
        legal = list(board.legal_moves)
        n_legal = len(legal)
        if n_legal <= 1 or _draw_reason_for_board(board, has_next_played_move=False):
            return {lk: None for lk in LENSES}

        mover = board.turn
        me = white_elo if mover == chess.WHITE else black_elo
        opp = black_elo if mover == chess.WHITE else white_elo
        mpv = min(MULTIPV_CHILD, n_legal)

        with _engine.analysis(board, chess.engine.Limit(nodes=nodes_child_main), multipv=mpv, game=object()) as an:
            for _ in an:
                pass
            lines = _dedup_multipv_lines(an.multipv, mover)
        if not lines:
            return {lk: None for lk in LENSES}

        wp_best = win_pct(lines[0]["score"].pov(mover))
        if wp_best < BLUNDER:
            return {lk: None for lk in LENSES}

        losses: dict[str, float] = {}
        for i in lines:
            u = i["pv"][0].uci()
            losses[u] = max(0.0, wp_best - win_pct(i["score"].pov(mover)))
        sorted_losses = sorted(losses.values())
        tail_loss = sorted_losses[-1] if n_legal > len(losses) else 0.0

        child_hist = deque(hist_deque, maxlen=_maia3_cfg.history)
        child_hist.append(tokenize_board(board))
        lens_probs = _maia3_lenses(board, child_hist, me, opp)

        need = set()
        for lkey in LENSES:
            lprobs = lens_probs.get(lkey)
            if not lprobs:
                continue
            cum = 0.0
            for mv, p in sorted(lprobs.items(), key=lambda kv: -kv[1]):
                if cum >= 0.94 or p < 0.015:
                    break
                cum += p
                if mv not in losses:
                    need.add(mv)

        for mv in sorted(need):
            try:
                w_mv, _ = _aux_eval(board, chess.Move.from_uci(mv), nodes=nodes_child_aux)
                losses[mv] = max(0.0, wp_best - w_mv)
            except Exception:
                pass

        if len(losses) >= n_legal and max(losses.values(), default=0.0) < BLUNDER:
            return {lk: None for lk in LENSES}

        lens_elos = {
            "game": me,
            "600": 600,
            "900": 900,
            "1200": 1200,
            "1500": 1500,
            "1800": 1800,
            "2100": 2100,
            "2400": 2400,
        }
        out: dict[str, float | None] = {}
        for lkey in LENSES:
            probs = _normalize(lens_probs[lkey])
            el = sum(p * (losses[mv] if mv in losses else tail_loss) for mv, p in probs.items())
            bm_raw = sum(p for mv, p in probs.items() if (losses[mv] if mv in losses else tail_loss) >= BLUNDER)
            out[lkey] = round(calibrate_miss_prob(bm_raw, el, float(lens_elos[lkey]), wp_best, tc, n_legal=n_legal), 4)
        return out
    finally:
        board.pop()


def analyze_ply_worker(task: dict) -> dict:
    """Worker pass: computes Stockfish MultiPV + Maia-3 (8-ply history) distributions for a single ply."""
    board, hist_deque = _board_and_history_tokens(task["initial_fen"], task["moves_before"], history_len=_maia3_cfg.history)
    mover = board.turn
    mover_key = "w" if mover == chess.WHITE else "b"
    me = task["white_elo"] if mover == chess.WHITE else task["black_elo"]
    opp = task["black_elo"] if mover == chess.WHITE else task["white_elo"]
    tc = task["tc"]

    nodes_main = int(task.get("nodes_main", NODES_MAIN))
    nodes_aux = int(task.get("nodes_aux", NODES_AUX))
    compute_miss_after = bool(task.get("compute_miss_after", False))
    nodes_child_main = int(task.get("nodes_child_main", NODES_CHILD_MAIN))
    nodes_child_aux = int(task.get("nodes_child_aux", NODES_CHILD_AUX))

    legal = list(board.legal_moves)
    n_legal = len(legal)
    draw_reason = _draw_reason_for_board(board, has_next_played_move=bool(task.get("uci")))
    if draw_reason or n_legal == 0:
        is_mate = draw_reason == "checkmate" or board.is_checkmate()
        wp_best = 0.0 if is_mate else 50.0
        eval_str = "#" if is_mate else "0.00"
        return {
            "ply": task["ply"],
            "move_num": task["move_num"],
            "mover": mover_key,
            "mover_elo": me,
            "tc": tc,
            "fen": task["fen"],
            "fen_after": task["fen_after"],
            "uci": task["uci"],
            "san": task["san"],
            "clock": task["clock"],
            "wp_mover": wp_best,
            "wp_white": wp_best if mover == chess.WHITE else (100.0 - wp_best),
            "eval_str": eval_str,
            "cp_white": (-10000 if mover == chess.WHITE else 10000) if is_mate else 0,
            "best_uci": None,
            "best_san": None,
            "margin5": 0,
            "n_legal": n_legal,
            "draw_reason": draw_reason or ("checkmate" if is_mate else "stalemate"),
            "no_miss_possible": False,
            "top_lines": [],
            "precomputed_miss_after": compute_miss_after,
            "played_loss": 0.0,
            "played_eval_str": eval_str,
            "_raw": {
                "losses": {},
                "tail_loss": 0.0,
                "eval_strs": {},
                "lens_probs": {lk: {} for lk in LENSES},
                "lens_meta": {lk: {"source": "terminal", "n_band": 0, "n_all": 0} for lk in LENSES},
                "san_cache": {},
                "child_miss_after": {},
            },
        }
    mpv = min(MULTIPV_MAIN, max(1, n_legal))

    with _engine.analysis(board, chess.engine.Limit(nodes=nodes_main), multipv=mpv, game=object()) as an:
        for _ in an:
            pass
        lines = _dedup_multipv_lines(an.multipv, mover)

    wp_best = win_pct(lines[0]["score"].pov(mover))
    eval_str, cp_white = format_eval_white(lines[0]["score"].white())
    best_move = lines[0]["pv"][0]
    best_uci = best_move.uci()
    best_san = board.san(best_move)

    losses: dict[str, float] = {}
    eval_strs: dict[str, str] = {}
    for i in lines:
        u = i["pv"][0].uci()
        losses[u] = max(0.0, wp_best - win_pct(i["score"].pov(mover)))
        eval_strs[u], _ = format_eval_white(i["score"].white())

    sorted_losses = sorted(losses.values())
    tail_loss = sorted_losses[-1] if n_legal > len(losses) else 0.0
    margin5 = sum(1 for v in sorted_losses if v < 5.0)

    # Single batched Maia-3 forward pass for all 8 rating lenses (natively calibrated from ply 0 onward!)
    lens_probs = _maia3_lenses(board, hist_deque, me, opp)
    lens_meta = {lkey: {"source": "maia3", "n_band": 0, "n_all": 0} for lkey in LENSES}

    # Blindly evaluate top human candidate moves across all lenses
    need = set()
    for lkey in LENSES:
        lprobs = lens_probs.get(lkey)
        if not lprobs:
            continue
        cum = 0.0
        for mv, p in sorted(lprobs.items(), key=lambda kv: -kv[1]):
            if cum >= MAIA_MASS or p < MAIA_MIN_P:
                break
            cum += p
            if mv not in losses:
                need.add(mv)

    for mv in sorted(need):
        try:
            w_mv, ev_mv = _aux_eval(board, chess.Move.from_uci(mv), nodes=nodes_aux)
            losses[mv] = max(0.0, wp_best - w_mv)
            eval_strs[mv] = ev_mv
        except Exception:
            pass

    san_cache = {mv_obj.uci(): board.san(mv_obj) for mv_obj in legal}

    top_lines = []
    for i in lines:
        u = i["pv"][0].uci()
        top_lines.append(
            {
                "uci": u,
                "san": san_cache.get(u, u),
                "eval": eval_strs[u],
                "loss": round(losses[u], 1),
                "pv_san": _format_pv_san(board, i["pv"], max_plies=8),
                "miss_after_by_lens": None,
            }
        )

    # For the final ply of the game (where there is no ply+1 main analysis), evaluate the played move
    played_uci = task["uci"]
    played_loss = None
    played_eval_str = None
    if task["is_last"] and played_uci:
        if played_uci in losses and not task["ends_in_mate"]:
            played_loss = losses[played_uci]
            played_eval_str = eval_strs.get(played_uci, eval_str)
        else:
            try:
                w_pl, ev_pl = _aux_eval(board, chess.Move.from_uci(played_uci), nodes=nodes_aux)
                played_loss = max(0.0, wp_best - w_pl)
                played_eval_str = ev_pl
            except Exception:
                played_loss = tail_loss
                played_eval_str = eval_str

    # Optional precomputed MISS AFTER for all top engine lines + viable Deep-Dive candidates
    # (Played move on non-final plies is linked directly from ply+1's full main search in _finalize_plies!)
    child_miss_after: dict[str, dict[str, float | None]] = {}
    if compute_miss_after:
        child_targets: set[str] = {ln["uci"] for ln in top_lines}
        for lkey in LENSES:
            lprobs = lens_probs.get(lkey) or {}
            ranked = sorted(lprobs.items(), key=lambda kv: -kv[1])
            picked_count = 0
            for mv, p in ranked:
                if picked_count >= 10:
                    break
                if mv in losses and (picked_count < 6 or p >= 0.005):
                    picked_count += 1
                    child_targets.add(mv)
            if best_uci:
                child_targets.add(best_uci)
        if not task["is_last"]:
            child_targets.discard(played_uci)
        for mv in sorted(child_targets):
            try:
                child_miss_after[mv] = _compute_child_miss_after(
                    board,
                    hist_deque,
                    chess.Move.from_uci(mv),
                    task["white_elo"],
                    task["black_elo"],
                    tc,
                    nodes_child_main=nodes_child_main,
                    nodes_child_aux=nodes_child_aux,
                )
            except Exception:
                pass

    return {
        "ply": task["ply"],
        "move_num": task["move_num"],
        "mover": mover_key,
        "mover_elo": me,
        "tc": tc,
        "fen": task["fen"],
        "fen_after": task["fen_after"],
        "uci": played_uci,
        "san": task["san"],
        "clock": task["clock"],
        "wp_mover": round(wp_best, 2),
        "wp_white": round(wp_best if mover == chess.WHITE else (100.0 - wp_best), 2),
        "eval_str": eval_str,
        "cp_white": cp_white,
        "best_uci": best_uci,
        "best_san": best_san,
        "margin5": margin5,
        "n_legal": n_legal,
        "top_lines": top_lines,
        "precomputed_miss_after": compute_miss_after,
        "played_loss": round(played_loss, 2) if played_loss is not None else None,
        "played_eval_str": played_eval_str,
        "_raw": {
            "losses": losses,
            "tail_loss": tail_loss,
            "eval_strs": eval_strs,
            "lens_probs": lens_probs,
            "lens_meta": lens_meta,
            "san_cache": san_cache,
            "child_miss_after": child_miss_after,
        },
    }


def _finalize_plies(raw_plies: list[dict]) -> list[dict]:
    """Fast sequential pass: links each ply's played outcome to ply+1's deeper 300k-node eval
    for full eval-bar continuity, while keeping Miss % strictly blind to the played move."""
    out = []
    n = len(raw_plies)
    for i, r in enumerate(raw_plies):
        raw = r.pop("_raw")
        losses = raw["losses"]
        tail_loss = raw["tail_loss"]
        eval_strs = raw["eval_strs"]
        lens_probs = raw["lens_probs"]
        lens_meta = raw.get("lens_meta", {})
        san_cache = raw["san_cache"]
        child_miss_after = raw.get("child_miss_after") or {}

        mover_is_white = r["mover"] == "w"
        wp_best = r["wp_mover"]
        best_uci = r["best_uci"]
        played_uci = r["uci"]

        # Link played_loss & played_eval_str to ply+1's main eval for seamless continuity
        if i + 1 < n:
            nxt = raw_plies[i + 1]
            wp_after_mover = nxt["wp_white"] if mover_is_white else (100.0 - nxt["wp_white"])
            played_loss = max(0.0, wp_best - wp_after_mover)
            played_eval_str = nxt["eval_str"]
        else:
            played_loss = r["played_loss"] if r["played_loss"] is not None else 0.0
            played_eval_str = r["played_eval_str"] or r["eval_str"]

        r["played_loss"] = round(played_loss, 2)
        r["played_eval_str"] = played_eval_str
        r["move_accuracy"] = round(move_accuracy_lichess(played_loss), 1)

        def loss_of(mv: str) -> float:
            return losses[mv] if mv in losses else tail_loss

        lens_elos = {
            "game": r["mover_elo"],
            "600": 600,
            "900": 900,
            "1200": 1200,
            "1500": 1500,
            "1800": 1800,
            "2100": 2100,
            "2400": 2400,
        }

        lenses_out = {}
        tc = r.get("tc", "rapid")
        n_legal = r["n_legal"]
        no_miss_possible = bool(
            r.get("no_miss_possible")
            or (n_legal > 1 and len(losses) >= n_legal and max(losses.values(), default=0.0) < BLUNDER)
        )
        r["no_miss_possible"] = no_miss_possible
        for lkey, raw_probs in lens_probs.items():
            lmeta = lens_meta.get(lkey, {"source": "maia3", "n_band": 0, "n_all": 0})
            src = lmeta.get("source", "maia3")
            if src == "low_data" or not raw_probs:
                lenses_out[lkey] = {
                    "low_data": True,
                    "source": "low_data",
                    "book_games": int(lmeta.get("n_all", 0)),
                    "mover_blunder_chance": None,
                    "raw_blunder_chance": None,
                    "mover_exp_loss": None,
                    "typical_wp_mover": None,
                    "typical_eval": None,
                    "maia_top_uci": None,
                    "maia_top_san": None,
                    "maia_p_best": None,
                    "candidates": [],
                }
                continue

            elo = float(lens_elos[lkey])
            probs = _normalize(raw_probs)
            el = sum(p * loss_of(mv) for mv, p in probs.items())
            bm_raw = sum(p for mv, p in probs.items() if loss_of(mv) >= BLUNDER)
            bm_cal = 0.0 if no_miss_possible else calibrate_miss_prob(bm_raw, el, elo, wp_best, tc, n_legal=n_legal)

            typical_wp_mover = max(0.0, wp_best - el)
            typical_wp_white = typical_wp_mover if mover_is_white else (100.0 - typical_wp_mover)
            top_mv = max(probs, key=probs.get) if probs else best_uci

            ranked = sorted(probs.items(), key=lambda kv: -kv[1])
            picked_mvs: list[str] = []
            for mv, p in ranked:
                if len(picked_mvs) >= 10:
                    break
                if mv in losses and (len(picked_mvs) < 6 or p >= 0.005):
                    picked_mvs.append(mv)
            # Always include Stockfish's best move and the played move, even if low human probability
            for must_mv in (best_uci, played_uci):
                if must_mv and must_mv not in picked_mvs:
                    picked_mvs.append(must_mv)
            picked_mvs.sort(key=lambda mv: -probs.get(mv, 0.0))

            cands = []
            for mv in picked_mvs:
                p = probs.get(mv, 0.0)
                ls = played_loss if (mv == played_uci and i + 1 < n) else loss_of(mv)
                ev = played_eval_str if (mv == played_uci and i + 1 < n) else eval_strs.get(mv, "")
                cand_entry = {
                    "uci": mv,
                    "san": san_cache.get(mv, mv),
                    "prob": round(p, 4),
                    "loss": round(ls, 1),
                    "eval": ev,
                    "is_best": mv == best_uci,
                }
                if mv in child_miss_after:
                    cand_entry["miss_after"] = child_miss_after[mv].get(lkey)
                cands.append(cand_entry)

            lenses_out[lkey] = {
                "low_data": False,
                "source": src,
                "book_games": int(lmeta.get("n_all", 0)),
                "mover_blunder_chance": round(bm_cal, 4),
                "raw_blunder_chance": round(bm_raw, 4),
                "mover_exp_loss": round(el, 2),
                "typical_wp_mover": round(typical_wp_mover, 1),
                "typical_eval": eval_str_from_wp_white(typical_wp_white),
                "maia_top_uci": top_mv,
                "maia_top_san": san_cache.get(top_mv, top_mv),
                "maia_p_best": round(probs.get(best_uci, 0.0), 4),
                "candidates": cands,
            }

        for ln in r.get("top_lines") or []:
            u = ln.get("uci")
            if u in child_miss_after:
                ln["miss_after_by_lens"] = child_miss_after[u]

        r["lenses"] = lenses_out
        out.append(r)

    # Second pass: link each non-final ply's played_uci MISS AFTER directly to ply+1's full search
    # so stepping forward (▶) matches the candidate table & top lines with exact continuity.
    for i in range(len(out) - 1):
        cur = out[i]
        if not cur.get("precomputed_miss_after"):
            continue
        nxt = out[i + 1]
        played_uci = cur["uci"]
        nxt_lost_floor = (
            nxt["wp_mover"] < BLUNDER
            or nxt["n_legal"] <= 1
            or bool(nxt.get("draw_reason"))
            or bool(nxt.get("no_miss_possible"))
        )
        played_miss_by_lens: dict[str, float | None] = {}
        for lkey in LENSES:
            nl = nxt["lenses"].get(lkey)
            if nxt_lost_floor or not nl or nl.get("low_data"):
                played_miss_by_lens[lkey] = None
            else:
                played_miss_by_lens[lkey] = nl.get("mover_blunder_chance")
        for ln in cur.get("top_lines") or []:
            if ln.get("uci") == played_uci:
                ln["miss_after_by_lens"] = played_miss_by_lens
        for lkey, ldata in cur["lenses"].items():
            for c in ldata.get("candidates") or []:
                if c.get("uci") == played_uci:
                    c["miss_after"] = played_miss_by_lens.get(lkey)

    return out


class GameAnalyzerPool:
    """Persistent worker pool so analyzing a game from the web UI skips model reload."""

    def __init__(self, workers: int = 6):
        self.workers = workers
        self._pool: Pool | None = None
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            if self._pool is None:
                ckpt_path = _ensure_maia3_cached()
                self._pool = Pool(self.workers, initializer=init_worker, initargs=(ckpt_path,))

    def close(self):
        with self._lock:
            if self._pool is not None:
                self._pool.terminate()
                self._pool.join()
                self._pool = None

    def parse_tasks(self, pgn_text: str) -> tuple[dict, list[dict]]:
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            raise ValueError("Could not parse a valid PGN game.")
        h = game.headers

        def _elo(k: str) -> int:
            try:
                return max(600, min(3000, int(h.get(k, "1600"))))
            except ValueError:
                return 1600

        welo = _elo("WhiteElo")
        belo = _elo("BlackElo")
        tc_raw = h.get("TimeControl", "600+0")
        tc = tc_category(tc_raw)
        initial_fen = game.board().fen()

        meta = {
            "event": h.get("Event", "Rated Game"),
            "site": h.get("Site", ""),
            "date": h.get("Date", ""),
            "white": h.get("White", "White"),
            "black": h.get("Black", "Black"),
            "white_elo": welo,
            "black_elo": belo,
            "result": h.get("Result", "*"),
            "time_control": tc_raw,
            "tc": tc,
            "opening": h.get("Opening", h.get("ECO", "")),
            "initial_fen": initial_fen,
        }

        nodes = list(game.mainline())
        if not nodes:
            raise ValueError("PGN game has no moves.")
        if len(nodes) > MAX_PLIES:
            raise ValueError(f"PGN has {len(nodes)} plies (limit is {MAX_PLIES}).")

        tasks = []
        board = game.board()
        moves_so_far: list[str] = []
        total = len(nodes)
        for i, node in enumerate(nodes):
            fen_before = board.fen()
            move_num = board.fullmove_number
            san = board.san(node.move)
            uci = node.move.uci()
            clk = node.clock()
            moves_before = list(moves_so_far)
            board.push(node.move)
            moves_so_far.append(uci)
            tasks.append(
                {
                    "ply": i,
                    "move_num": move_num,
                    "initial_fen": initial_fen,
                    "moves_before": moves_before,
                    "fen": fen_before,
                    "fen_after": board.fen(),
                    "san": san,
                    "uci": uci,
                    "clock": clk,
                    "white_elo": welo,
                    "black_elo": belo,
                    "tc": tc,
                    "is_last": (i == total - 1),
                    "ends_in_mate": (i == total - 1 and board.is_checkmate()),
                }
            )
        return meta, tasks

    def analyze_tasks_iter(
        self,
        meta: dict,
        tasks: list[dict],
        nodes_main: int | None = None,
        nodes_aux: int | None = None,
        compute_miss_after: bool = False,
        nodes_child_main: int | None = None,
        nodes_child_aux: int | None = None,
    ):
        self.start()
        t0 = time.time()
        effective_nodes = int(nodes_main) if nodes_main is not None else NODES_MAIN
        enriched_tasks = []
        for task in tasks:
            t = dict(task)
            if nodes_main is not None:
                t["nodes_main"] = int(nodes_main)
            if nodes_aux is not None:
                t["nodes_aux"] = int(nodes_aux)
            if compute_miss_after:
                t["compute_miss_after"] = True
            if nodes_child_main is not None:
                t["nodes_child_main"] = int(nodes_child_main)
            if nodes_child_aux is not None:
                t["nodes_child_aux"] = int(nodes_child_aux)
            enriched_tasks.append(t)

        total = len(enriched_tasks)
        raw_results = [None] * total
        done = 0
        for res in self._pool.imap_unordered(analyze_ply_worker, enriched_tasks, chunksize=1):
            raw_results[res["ply"]] = res
            done += 1
            yield {"type": "progress", "done": done, "total": total}

        plies = _finalize_plies(raw_results)
        summary = _build_summary(plies)
        yield {
            "type": "result",
            "meta": meta,
            "plies": plies,
            "summary": summary,
            "precomputed_nodes": effective_nodes,
            "precomputed_miss_after": compute_miss_after,
            "elapsed_sec": round(time.time() - t0, 1),
        }

    def analyze_iter(self, pgn_text: str, **kwargs):
        meta, tasks = self.parse_tasks(pgn_text)
        yield from self.analyze_tasks_iter(meta, tasks, **kwargs)

    def analyze_sync(self, pgn_text: str, **kwargs) -> dict:
        final = None
        for ev in self.analyze_iter(pgn_text, **kwargs):
            if ev["type"] == "result":
                final = ev
        return final


def _build_summary(plies: list[dict]) -> dict:
    out = {}
    for lkey in LENSES:
        side_stats = {}
        for side in ("w", "b"):
            sp = [p for p in plies if p["mover"] == side]
            if not sp:
                side_stats[side] = {}
                continue
            raw_acc = sum(p["move_accuracy"] for p in sp) / len(sp)
            actual_loss = sum(p["played_loss"] for p in sp)
            scored = [p for p in sp if not p["lenses"][lkey].get("low_data") and p["lenses"][lkey].get("mover_exp_loss") is not None]
            if scored:
                exp_avg_loss = sum(p["lenses"][lkey]["mover_exp_loss"] for p in scored) / len(scored)
                scored_actual_avg = sum(p["played_loss"] for p in scored) / len(scored)
                clutch_per_move = exp_avg_loss - scored_actual_avg
            else:
                exp_avg_loss = 0.0
                clutch_per_move = 0.0
            side_stats[side] = {
                "moves": len(sp),
                "raw_accuracy": round(raw_acc, 1),
                "avg_loss": round(actual_loss / len(sp), 2),
                "expected_avg_loss": round(exp_avg_loss, 2),
                "clutch_per_move": round(clutch_per_move, 2),
            }
        out[lkey] = side_stats
    return out
