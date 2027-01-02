"""Unit and API regression tests for the TwoBars minimalist app.

Runnable via either:
  .venv/bin/python -m unittest discover -s tests -v
  pytest -v
"""
from __future__ import annotations

import hashlib
import json
import os
import unittest

import chess
import chess.engine
from fastapi.testclient import TestClient

from app import analyzer as an
from app import server as srv


class TestLichessIdParsing(unittest.TestCase):
    def test_valid_urls_and_ids(self):
        self.assertEqual(srv._extract_lichess_id("https://lichess.org/pyRqfxay"), "pyRqfxay")
        self.assertEqual(srv._extract_lichess_id("https://lichess.org/pyRqfxay/black#42"), "pyRqfxay")
        self.assertEqual(srv._extract_lichess_id("https://lichess.org/game/pyRqfxay"), "pyRqfxay")
        self.assertEqual(srv._extract_lichess_id("https://lichess.org/pyRqfxay1234"), "pyRqfxay")
        self.assertEqual(srv._extract_lichess_id("pyRqfxay"), "pyRqfxay")
        self.assertEqual(srv._extract_lichess_id("pyRqfxayABCD"), "pyRqfxay")

    def test_rejects_reserved_and_invalid_inputs(self):
        for bad in [
            "https://lichess.org/training/12345678",
            "https://lichess.org/analysis/standard",
            "https://lichess.org/puzzles",
            "training",
            "short",
            "waytoolongstring12345",
            "bad!char",
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                srv._extract_lichess_id(bad)


class TestAnalyzerMathAndParsing(unittest.TestCase):
    def test_win_pct_symmetry_and_mates(self):
        wp_pos = an.win_pct(chess.engine.Cp(200))
        wp_neg = an.win_pct(chess.engine.Cp(-200))
        self.assertAlmostEqual(wp_pos + wp_neg, 100.0, places=6)
        self.assertAlmostEqual(an.win_pct(chess.engine.Cp(0)), 50.0, places=6)
        self.assertEqual(an.win_pct(chess.engine.Mate(3)), 100.0)
        self.assertEqual(an.win_pct(chess.engine.Mate(-3)), 0.0)

    def test_eval_inverse_near_equal(self):
        self.assertEqual(an.eval_str_from_wp_white(50.0), "0.00")
        self.assertEqual(an.format_eval_white(chess.engine.Cp(0)), ("0.00", 0))
        self.assertEqual(an.format_eval_white(chess.engine.Cp(25)), ("+0.25", 25))
        self.assertEqual(an.format_eval_white(chess.engine.Cp(-25)), ("-0.25", -25))
        # 10% drop from 50% -> 40% is ~-1.10 pawns
        self.assertEqual(an.eval_str_from_wp_white(40.0), "-1.10")

    def test_move_accuracy_bounds_and_monotonicity(self):
        a0 = an.move_accuracy_lichess(0.0)
        a5 = an.move_accuracy_lichess(5.0)
        a15 = an.move_accuracy_lichess(15.0)
        self.assertAlmostEqual(a0, 100.0, places=3)
        self.assertTrue(0.0 <= a15 < a5 < a0 <= 100.0)

    def test_board_and_history_tokens_lengths_and_midgame_fen(self):
        # 1. Startpos + 10 plies -> keeps only the last 8 boards in history deque
        moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7"]
        b, hist = an._board_and_history_tokens(chess.STARTING_FEN, moves, history_len=8)
        self.assertEqual(len(hist), 8)
        self.assertEqual(b.ply(), 10)

        # 2. Custom midgame FEN with 0 moves_before -> seeds deque cleanly with 1 board
        mid_fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 25"
        b2, hist2 = an._board_and_history_tokens(mid_fen, [], history_len=8)
        self.assertEqual(len(hist2), 1)
        self.assertEqual(b2.fen(), mid_fen)

    def test_calibrate_miss_prob_monotonicity_and_boundaries(self):
        # Impossible to lose >=10% win probability when n_legal == 1 or wp_best < 10%
        self.assertEqual(an.calibrate_miss_prob(0.5, 10.0, 1500, 50.0, "rapid", n_legal=1), 0.0)
        self.assertEqual(an.calibrate_miss_prob(0.5, 10.0, 1500, 5.0, "rapid", n_legal=20), 0.0)

        # Strictly non-increasing with Elo for fixed position inputs across [600..2800] & all 5 eval regimes
        elos = [600, 800, 1000, 1200, 1500, 1800, 2100, 2400, 2800]
        for bm, el, wp in [
            (0.05, 1.0, 50.0),
            (0.45, 12.0, 50.0),
            (0.60, 15.0, 72.0),   # advantage
            (0.55, 14.0, 88.0),   # big_winning
            (0.60, 15.0, 28.0),   # defending
            (0.50, 11.0, 14.0),   # desperate
        ]:
            vals = [an.calibrate_miss_prob(bm, el, float(e), wp, "blitz", n_legal=25) for e in elos]
            for a, b in zip(vals, vals[1:]):
                self.assertGreaterEqual(a + 1e-12, b, msg=f"Non-monotonic Elo calibration: {vals}")
                self.assertTrue(0.0 <= b <= 1.0)

        # Clamping check: extreme winning evals beyond 90% win% stay bounded & smooth
        p_win90 = an.calibrate_miss_prob(0.30, 8.0, 1800, 90.0, "rapid")
        p_win98 = an.calibrate_miss_prob(0.30, 8.0, 1800, 98.0, "rapid")
        self.assertAlmostEqual(p_win90, p_win98, places=6)

    def test_parse_tasks_custom_fen_black_to_move(self):
        pgn = (
            '[Event "Custom"]\n'
            '[SetUp "1"]\n'
            '[FEN "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 25"]\n'
            '[WhiteElo "400"]\n'
            '[BlackElo "3500"]\n'
            '[TimeControl "180+0"]\n\n'
            "25... O-O 26. d3 d6 *"
        )
        pool = an.GameAnalyzerPool(workers=1)
        meta, tasks = pool.parse_tasks(pgn)
        self.assertEqual(meta["white_elo"], 600)  # clamped
        self.assertEqual(meta["black_elo"], 3000)  # clamped
        self.assertEqual(meta["tc"], "blitz")
        self.assertEqual(len(tasks), 3)
        self.assertEqual([t["move_num"] for t in tasks], [25, 26, 26])
        self.assertEqual(tasks[0]["moves_before"], [])
        self.assertEqual(tasks[1]["moves_before"], ["e8g8"])
        self.assertEqual(tasks[2]["moves_before"], ["e8g8", "d2d3"])
        self.assertFalse(tasks[0]["is_last"])
        self.assertTrue(tasks[2]["is_last"])

    def test_parse_tasks_enforces_max_plies_and_empty_pgn(self):
        pool = an.GameAnalyzerPool(workers=1)
        with self.assertRaises(ValueError):
            pool.parse_tasks('[Event "Empty"]\n\n*')
        # Build a valid repetition PGN exceeding MAX_PLIES
        rep_moves = " ".join(["Nf3 Nf6 Ng1 Ng8"] * ((an.MAX_PLIES // 4) + 2))
        with self.assertRaises(ValueError):
            pool.parse_tasks(f'[Event "Long"]\n\n{rep_moves} *')

    def test_finalize_plies_continuity_and_blindness(self):
        """played_loss / played_eval_str must link to ply+1 while Miss % stays blind."""
        raw_plies = [
            {
                "ply": 0,
                "move_num": 1,
                "mover": "w",
                "mover_elo": 1600,
                "fen": chess.STARTING_FEN,
                "fen_after": chess.STARTING_FEN,
                "uci": "e2e4",
                "san": "e4",
                "clock": 300.0,
                "wp_mover": 52.0,
                "wp_white": 52.0,
                "eval_str": "+0.20",
                "cp_white": 20,
                "best_uci": "d2d4",
                "best_san": "d4",
                "margin5": 2,
                "n_legal": 20,
                "played_loss": None,
                "played_eval_str": None,
                "_raw": {
                    "losses": {"d2d4": 0.0, "e2e4": 15.0},  # shallow aux said 15% loss
                    "tail_loss": 15.0,
                    "eval_strs": {"d2d4": "+0.20", "e2e4": "-1.50"},
                    "lens_probs": {k: {"d2d4": 0.5, "e2e4": 0.5} for k in an.LENSES},
                    "san_cache": {"d2d4": "d4", "e2e4": "e4"},
                },
            },
            {
                "ply": 1,
                "move_num": 1,
                "mover": "b",
                "mover_elo": 1600,
                "fen": chess.STARTING_FEN,
                "fen_after": chess.STARTING_FEN,
                "uci": "e7e5",
                "san": "e5",
                "clock": 300.0,
                "wp_mover": 49.0,  # Black POV -> White is 51.0% (only 1.0% loss, not 15%!)
                "wp_white": 51.0,
                "eval_str": "+0.10",
                "cp_white": 10,
                "best_uci": "e7e5",
                "best_san": "e5",
                "margin5": 1,
                "n_legal": 20,
                "played_loss": 0.0,
                "played_eval_str": "+0.10",
                "_raw": {
                    "losses": {"e7e5": 0.0},
                    "tail_loss": 0.0,
                    "eval_strs": {"e7e5": "+0.10"},
                    "lens_probs": {k: {"e7e5": 1.0} for k in an.LENSES},
                    "san_cache": {"e7e5": "e5"},
                },
            },
        ]
        plies = an._finalize_plies(raw_plies)
        # Continuity: ply 0's played_eval_str and played_loss come from ply 1 (+0.10, loss = 1.0%)
        self.assertEqual(plies[0]["played_eval_str"], "+0.10")
        self.assertAlmostEqual(plies[0]["played_loss"], 1.0, places=2)
        # Candidate display for played move also reflects +0.10 for continuity
        e4_cand = [c for c in plies[0]["lenses"]["game"]["candidates"] if c["uci"] == "e2e4"][0]
        self.assertEqual(e4_cand["eval"], "+0.10")
        self.assertAlmostEqual(e4_cand["loss"], 1.0, places=1)

    def test_finalize_plies_always_includes_played_and_best_even_if_low_prob(self):
        """Played move and SF best move must always appear in candidates even outside top 10 human picks."""
        # 12 moves where played/best (`f1f4`) is ranked 12th at 0.3% probability
        fake_mvs = [f"a2a{k}" for k in range(1, 12)] + ["c1f4"]
        probs = {mv: 0.09 for mv in fake_mvs[:11]}
        probs["c1f4"] = 0.003
        losses = {mv: 15.0 for mv in fake_mvs[:11]}
        losses["c1f4"] = 0.0
        eval_strs = {mv: "-2.50" for mv in fake_mvs[:11]}
        eval_strs["c1f4"] = "-0.60"
        raw_plies = [
            {
                "ply": 0,
                "move_num": 16,
                "mover": "w",
                "mover_elo": 2710,
                "tc": "rapid",
                "fen": chess.STARTING_FEN,
                "fen_after": chess.STARTING_FEN,
                "uci": "c1f4",
                "san": "Bf4",
                "clock": 2300.0,
                "wp_mover": 44.0,
                "wp_white": 44.0,
                "eval_str": "-0.60",
                "cp_white": -60,
                "best_uci": "c1f4",
                "best_san": "Bf4",
                "margin5": 1,
                "n_legal": 30,
                "played_loss": 0.0,
                "played_eval_str": "-0.60",
                "_raw": {
                    "losses": losses,
                    "tail_loss": 20.0,
                    "eval_strs": eval_strs,
                    "lens_probs": {k: probs for k in an.LENSES},
                    "san_cache": {mv: mv for mv in fake_mvs},
                },
            }
        ]
        plies = an._finalize_plies(raw_plies)
        cand_ucis = [c["uci"] for c in plies[0]["lenses"]["game"]["candidates"]]
        self.assertIn("c1f4", cand_ucis)
        self.assertGreaterEqual(len(cand_ucis), 10)

    def test_finalize_plies_handles_low_data_gracefully(self):
        """Early out-of-book `low_data` plies must omit Miss % without breaking summary math."""
        raw_plies = [
            {
                "ply": 0,
                "move_num": 1,
                "mover": "w",
                "mover_elo": 1800,
                "tc": "rapid",
                "fen": chess.STARTING_FEN,
                "fen_after": chess.STARTING_FEN,
                "uci": "h2h4",
                "san": "h4",
                "clock": 600.0,
                "wp_mover": 52.0,
                "wp_white": 52.0,
                "eval_str": "+0.20",
                "cp_white": 20,
                "best_uci": "e2e4",
                "best_san": "e4",
                "margin5": 5,
                "n_legal": 20,
                "played_loss": 4.0,
                "played_eval_str": "-0.10",
                "_raw": {
                    "losses": {"e2e4": 0.0, "h2h4": 4.0},
                    "tail_loss": 4.0,
                    "eval_strs": {"e2e4": "+0.20", "h2h4": "-0.10"},
                    "lens_probs": {k: None for k in an.LENSES},
                    "lens_meta": {k: {"source": "low_data", "n_band": 0, "n_all": 0} for k in an.LENSES},
                    "san_cache": {"e2e4": "e4", "h2h4": "h4"},
                },
            }
        ]
        plies = an._finalize_plies(raw_plies)
        ld = plies[0]["lenses"]["game"]
        self.assertTrue(ld["low_data"])
        self.assertIsNone(ld["mover_blunder_chance"])
        self.assertEqual(ld["candidates"], [])
        summary = an._build_summary(plies)
        self.assertEqual(summary["game"]["w"]["expected_avg_loss"], 0.0)

    def test_format_pv_san_dedup_and_miss_after_continuity(self):
        b = chess.Board()
        pv = [chess.Move.from_uci(u) for u in ("e2e4", "e7e5", "g1f3")]
        self.assertEqual(an._format_pv_san(b, pv), "1. e4 e5 2. Nf3")
        b.push(pv[0])
        self.assertEqual(an._format_pv_san(b, pv[1:]), "1... e5 2. Nf3")

        # Deduplicate duplicate root moves from mid-iteration MultiPV, preferring deeper depth
        infos = [
            {"depth": 12, "pv": [chess.Move.from_uci("e7e5")], "score": chess.engine.PovScore(chess.engine.Cp(10), chess.BLACK)},
            {"depth": 13, "pv": [chess.Move.from_uci("e7e5")], "score": chess.engine.PovScore(chess.engine.Cp(25), chess.BLACK)},
            {"depth": 12, "pv": [chess.Move.from_uci("c7c5")], "score": chess.engine.PovScore(chess.engine.Cp(15), chess.BLACK)},
        ]
        deduped = an._dedup_multipv_lines(infos, chess.BLACK)
        self.assertEqual([i["pv"][0].uci() for i in deduped], ["e7e5", "c7c5"])
        self.assertEqual(deduped[0]["depth"], 13)

        # Played move's MISS AFTER links directly to ply+1's finalized MISS probability
        raw_plies = [
            {
                "ply": 0,
                "move_num": 1,
                "mover": "w",
                "mover_elo": 1800,
                "tc": "rapid",
                "fen": chess.STARTING_FEN,
                "fen_after": chess.STARTING_FEN,
                "uci": "e2e4",
                "san": "e4",
                "clock": 300.0,
                "wp_mover": 52.0,
                "wp_white": 52.0,
                "eval_str": "+0.20",
                "cp_white": 20,
                "best_uci": "e2e4",
                "best_san": "e4",
                "margin5": 2,
                "n_legal": 20,
                "top_lines": [
                    {"uci": "e2e4", "san": "e4", "eval": "+0.20", "loss": 0.0, "pv_san": "1. e4 e5", "miss_after_by_lens": None},
                    {"uci": "d2d4", "san": "d4", "eval": "+0.18", "loss": 0.2, "pv_san": "1. d4 d5", "miss_after_by_lens": None},
                ],
                "precomputed_miss_after": True,
                "played_loss": None,
                "played_eval_str": None,
                "_raw": {
                    "losses": {"e2e4": 0.0, "d2d4": 0.2},
                    "tail_loss": 5.0,
                    "eval_strs": {"e2e4": "+0.20", "d2d4": "+0.18"},
                    "lens_probs": {k: {"e2e4": 0.6, "d2d4": 0.4} for k in an.LENSES},
                    "san_cache": {"e2e4": "e4", "d2d4": "d4"},
                    "child_miss_after": {"d2d4": {k: 0.1234 for k in an.LENSES}},
                },
            },
            {
                "ply": 1,
                "move_num": 1,
                "mover": "b",
                "mover_elo": 1800,
                "tc": "rapid",
                "fen": chess.STARTING_FEN,
                "fen_after": chess.STARTING_FEN,
                "uci": "e7e5",
                "san": "e5",
                "clock": 300.0,
                "wp_mover": 48.0,
                "wp_white": 52.0,
                "eval_str": "+0.20",
                "cp_white": 20,
                "best_uci": "e7e5",
                "best_san": "e5",
                "margin5": 1,
                "n_legal": 20,
                "top_lines": [],
                "precomputed_miss_after": True,
                "played_loss": 0.0,
                "played_eval_str": "+0.20",
                "_raw": {
                    "losses": {"e7e5": 0.0, "a7a5": 18.0},
                    "tail_loss": 18.0,
                    "eval_strs": {"e7e5": "+0.20", "a7a5": "+2.10"},
                    "lens_probs": {k: {"e7e5": 0.5, "a7a5": 0.5} for k in an.LENSES},
                    "san_cache": {"e7e5": "e5", "a7a5": "a5"},
                    "child_miss_after": {},
                },
            },
        ]
        plies = an._finalize_plies(raw_plies)
        nxt_miss = plies[1]["lenses"]["game"]["mover_blunder_chance"]
        self.assertGreater(nxt_miss, 0.0)
        e4_line = [ln for ln in plies[0]["top_lines"] if ln["uci"] == "e2e4"][0]
        d4_line = [ln for ln in plies[0]["top_lines"] if ln["uci"] == "d2d4"][0]
        self.assertEqual(e4_line["miss_after_by_lens"]["game"], nxt_miss)
        self.assertEqual(d4_line["miss_after_by_lens"]["game"], 0.1234)
        e4_cand = [c for c in plies[0]["lenses"]["game"]["candidates"] if c["uci"] == "e2e4"][0]
        self.assertEqual(e4_cand["miss_after"], nxt_miss)

    def test_draw_reason_tiers_otb_vs_automatic(self):
        # Tier 1: automatic across all rulesets
        self.assertEqual(an._draw_reason_for_board(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")), "stalemate")
        self.assertEqual(an._draw_reason_for_board(chess.Board("8/8/8/4k3/8/8/8/4K3 w - - 0 1")), "insufficient")
        self.assertEqual(an._draw_reason_for_board(chess.Board("4k3/8/8/8/8/8/4R3/4K3 w - - 150 90")), "seventy_five_move")

        # Tier 2: 50-move distinguishes end vs claimable OTB continuation
        b50 = chess.Board("4k3/8/8/8/8/8/4R3/4K3 w - - 100 60")
        self.assertEqual(an._draw_reason_for_board(b50, has_next_played_move=False), "fifty_move")
        self.assertEqual(an._draw_reason_for_board(b50, has_next_played_move=True), "fifty_move_claimable")

        # Tier 2: 3-fold short-circuits at game end, but continues normally if OTB PGN has next move
        b_rep = chess.Board()
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"):
            b_rep.push(chess.Move.from_uci(uci))
        self.assertEqual(an._draw_reason_for_board(b_rep, has_next_played_move=False), "threefold")
        self.assertIsNone(an._draw_reason_for_board(b_rep, has_next_played_move=True))

        # Tier 1: 5-fold is automatic even if extra moves exist
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"):
            b_rep.push(chess.Move.from_uci(uci))
        self.assertEqual(an._draw_reason_for_board(b_rep, has_next_played_move=True), "fivefold")

    def test_finalize_plies_all_safe_no_miss_possible(self):
        """When 100% of legal moves are evaluated and none loses >=10%, MISS must be 0.0 and linked miss_after None."""
        raw_plies = [
            {
                "ply": 0,
                "move_num": 72,
                "mover": "b",
                "mover_elo": 1900,
                "tc": "rapid",
                "fen": "8/8/8/8/8/5kp1/8/6K1 b - - 0 72",
                "fen_after": "8/8/8/8/8/5k2/6p1/6K1 w - - 0 73",
                "uci": "g3g2",
                "san": "g2",
                "clock": 60.0,
                "wp_mover": 50.0,
                "wp_white": 50.0,
                "eval_str": "+0.00",
                "cp_white": 0,
                "best_uci": "g3g2",
                "best_san": "g2",
                "margin5": 0,
                "n_legal": 6,
                "top_lines": [
                    {"uci": "g3g2", "san": "g2", "eval": "+0.00", "loss": 0.0, "pv_san": "72... g2", "miss_after_by_lens": None},
                ],
                "precomputed_miss_after": True,
                "played_loss": 0.0,
                "played_eval_str": "+0.00",
                "_raw": {
                    "losses": {"g3g2": 0.0, "f3e3": 15.0},
                    "tail_loss": 15.0,
                    "eval_strs": {"g3g2": "+0.00", "f3e3": "+1.50"},
                    "lens_probs": {k: {"g3g2": 0.8, "f3e3": 0.2} for k in an.LENSES},
                    "san_cache": {"g3g2": "g2", "f3e3": "Ke3"},
                    "child_miss_after": {},
                },
            },
            {
                "ply": 1,
                "move_num": 73,
                "mover": "w",
                "mover_elo": 1900,
                "tc": "rapid",
                "fen": "8/8/8/8/8/5k2/6p1/6K1 w - - 0 73",
                "fen_after": "8/8/8/8/8/5k2/6p1/5K2 b - - 1 73",
                "uci": "g1f1",
                "san": "Kf1",
                "clock": 60.0,
                "wp_mover": 50.0,
                "wp_white": 50.0,
                "eval_str": "+0.00",
                "cp_white": 0,
                "best_uci": "g1f1",
                "best_san": "Kf1",
                "margin5": 0,
                "n_legal": 2,
                "top_lines": [],
                "precomputed_miss_after": True,
                "played_loss": 0.0,
                "played_eval_str": "+0.00",
                "_raw": {
                    "losses": {"g1f1": 0.0, "g1h2": 0.0},
                    "tail_loss": 0.0,
                    "eval_strs": {"g1f1": "+0.00", "g1h2": "+0.00"},
                    "lens_probs": {k: {"g1f1": 0.6, "g1h2": 0.4} for k in an.LENSES},
                    "san_cache": {"g1f1": "Kf1", "g1h2": "Kh2"},
                    "child_miss_after": {},
                },
            },
        ]
        plies = an._finalize_plies(raw_plies)
        self.assertTrue(plies[1]["no_miss_possible"])
        self.assertEqual(plies[1]["lenses"]["game"]["mover_blunder_chance"], 0.0)
        g2_line = plies[0]["top_lines"][0]
        self.assertIsNone(g2_line["miss_after_by_lens"]["game"])


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(srv.app)

    def test_index_and_samples(self):
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("TwoBars", r_idx.text)
        self.assertIn("MISS", r_idx.text)
        self.assertIn("https://twobars.org/static/og-image.png", r_idx.text)

        r_js = self.client.get("/static/app.js")
        self.assertEqual(r_js.status_code, 200)
        self.assertIn("escapeHtml", r_js.text)
        self.assertIn("isAllLegalSafe", r_js.text)
        self.assertIn("drawReasonMessage", r_js.text)

        # Verify browser live-engine & social assets are mounted & served cleanly
        for asset in (
            "/static/og-image.png",
            "/static/live_engine.js",
            "/static/maia_worker.js",
            "/static/engine/chess.js",
            "/static/engine/stockfish-19-lite-single.js",
            "/static/engine/maia3-5m-fp16w.onnx",
        ):
            r_a = self.client.get(asset)
            self.assertEqual(r_a.status_code, 200, msg=f"Missing browser engine asset {asset}")

        r_list = self.client.get("/api/samples")
        self.assertEqual(r_list.status_code, 200)
        samples = r_list.json()["samples"]
        self.assertGreaterEqual(len(samples), 3)

        for s in samples:
            r_g = self.client.get(f"/api/samples/{s['id']}")
            self.assertEqual(r_g.status_code, 200)
            g = r_g.json()
            self.assertGreater(len(g["plies"]), 10)
            self.assertLess(g["highlight_ply"], len(g["plies"]))
            for lkey in an.LENSES:
                self.assertIn(lkey, g["plies"][0]["lenses"])
            # Verify minimalist schema & eval continuity across all plies
            for i in range(len(g["plies"]) - 1):
                self.assertEqual(g["plies"][i]["played_eval_str"], g["plies"][i + 1]["eval_str"])

    def test_sample_traversal_and_invalid_analyze_requests(self):
        self.assertEqual(self.client.get("/api/samples/..%2F..%2Fetc%2Fpasswd").status_code, 404)
        self.assertEqual(self.client.post("/api/analyze", json={}).status_code, 400)
        self.assertEqual(
            self.client.post("/api/analyze", json={"lichess_id": "https://lichess.org/training/12345678"}).status_code,
            400,
        )
        self.assertEqual(self.client.post("/api/analyze", json={"pgn": '[Event "Empty"]\n\n*'}).status_code, 400)

    def test_analysis_lru_cache_hit(self):
        pgn = '[Event "Cached"]\n[Result "1-0"]\n\n1. e4 e5 1-0'
        key = hashlib.sha256(pgn.strip().encode("utf-8")).hexdigest()
        sentinel = {"type": "result", "meta": {"white": "W"}, "plies": [], "summary": {}, "elapsed_sec": 0.0}
        srv._lru_set(srv._analysis_cache, key, sentinel)
        try:
            resp = self.client.post("/api/analyze", json={"pgn": pgn})
            self.assertEqual(resp.status_code, 200)
            ev = json.loads(resp.text.strip())
            self.assertEqual(ev, sentinel)
        finally:
            with srv._cache_lock:
                srv._analysis_cache.pop(key, None)


if __name__ == "__main__":
    unittest.main()
