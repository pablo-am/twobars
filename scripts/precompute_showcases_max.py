"""Re-analyze all curated showcase games at Max engine settings (1M nodes + full Top-8 PV + MISS AFTER).

Preserves each showcase's PGN, title, subtitle, highlight_ply, default_flipped, and key_moments,
then prints exact values at every key moment so captions can be verified against the new 1M-node cache.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

from multiprocessing import Pool

import chess

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import analyzer as an  # noqa: E402
from app.analyzer import GameAnalyzerPool  # noqa: E402

NODES_MAIN = 1_000_000
NODES_AUX = 180_000
NODES_CHILD_MAIN = 300_000
NODES_CHILD_AUX = 70_000


def _build_end_position_task(data: dict) -> dict | None:
    plies = data.get("plies") or []
    if not plies:
        return None
    meta = data["meta"]
    last = plies[-1]
    end_fen = last["fen_after"]
    b = chess.Board(end_fen)
    if b.is_game_over(claim_draw=False) and not any(b.legal_moves):
        return None
    return {
        "ply": len(plies),
        "move_num": b.fullmove_number,
        "initial_fen": meta.get("initial_fen", chess.STARTING_FEN),
        "moves_before": [p["uci"] for p in plies],
        "fen": end_fen,
        "fen_after": end_fen,
        "san": None,
        "uci": None,
        "clock": None,
        "white_elo": int(meta.get("white_elo", 1600)),
        "black_elo": int(meta.get("black_elo", 1600)),
        "tc": meta.get("tc", "rapid"),
        "is_last": True,
        "ends_in_mate": False,
        "nodes_main": NODES_MAIN,
        "nodes_aux": NODES_AUX,
        "compute_miss_after": True,
        "nodes_child_main": NODES_CHILD_MAIN,
        "nodes_child_aux": NODES_CHILD_AUX,
    }


def _compute_end_positions(paths: list[str]) -> None:
    loaded = {}
    tasks = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        loaded[path] = data
        t = _build_end_position_task(data)
        if t is not None:
            t["_path"] = path
            tasks.append(t)

    if not tasks:
        return
    t0 = time.time()
    ckpt = an._ensure_maia3_cached()
    with Pool(min(4, len(tasks)), initializer=an.init_worker, initargs=(ckpt,)) as pool:
        results = pool.map(an.analyze_ply_worker, tasks)

    for task, raw in zip(tasks, results):
        path = task["_path"]
        finalized = an._finalize_plies([raw])[0]
        data = loaded[path]
        data["end_position"] = finalized
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))
        lg = finalized["lenses"]["game"]
        bc = lg.get("mover_blunder_chance")
        miss_s = f"{round(bc * 100)}%" if bc is not None else "—"
        print(
            f"  end_position {os.path.basename(path)}: eval={finalized['eval_str']} "
            f"wp_mover={finalized['wp_mover']} MISS(game)={miss_s} "
            f"n_legal={finalized['n_legal']} top_lines={len(finalized.get('top_lines', []))}",
            flush=True,
        )
    print(f"Computed {len(tasks)} showcase end_positions in {time.time() - t0:.1f}s.", flush=True)


def main():
    root = os.path.join(os.path.dirname(__file__), "..")
    sample_dir = os.path.join(root, "app", "sample_games")
    paths = sorted(glob.glob(os.path.join(sample_dir, "*.json")))
    if not paths:
        raise SystemExit("No showcase JSON files found in app/sample_games/")

    if "--end-only" in sys.argv:
        _compute_end_positions(paths)
        return

    workers = min(10, max(4, (os.cpu_count() or 8) - 2))
    print(
        f"Re-analyzing {len(paths)} showcases at Max settings "
        f"(main={NODES_MAIN:,}, aux={NODES_AUX:,}, child_main={NODES_CHILD_MAIN:,}, "
        f"child_aux={NODES_CHILD_AUX:,}, workers={workers})...",
        flush=True,
    )

    t_all = time.time()
    pool = GameAnalyzerPool(workers=workers)
    pool.start()
    try:
        for path in paths:
            slug = os.path.basename(path)
            with open(path) as f:
                old = json.load(f)
            pgn = old.get("pgn")
            if not pgn:
                print(f"Skipping {slug}: missing pgn field", flush=True)
                continue

            print(f"\n=== {slug} ({old.get('showcase_title')}) ===", flush=True)
            t0 = time.time()
            res = None
            for ev in pool.analyze_iter(
                pgn,
                nodes_main=NODES_MAIN,
                nodes_aux=NODES_AUX,
                compute_miss_after=True,
                nodes_child_main=NODES_CHILD_MAIN,
                nodes_child_aux=NODES_CHILD_AUX,
            ):
                if ev["type"] == "progress":
                    done, tot = ev["done"], ev["total"]
                    if done % 10 == 0 or done == tot:
                        print(f"  progress: {done}/{tot} plies ({time.time() - t0:.1f}s)", flush=True)
                elif ev["type"] == "result":
                    res = ev

            assert res is not None
            # Preserve showcase metadata
            for k in ("showcase_title", "showcase_subtitle", "highlight_ply", "default_flipped", "key_moments", "pgn"):
                if k in old:
                    res[k] = old[k]
            res.pop("type", None)

            with open(path, "w") as f:
                json.dump(res, f, separators=(",", ":"))
            size_kb = os.path.getsize(path) / 1024.0
            print(
                f"  saved {slug}: {len(res['plies'])} plies, {size_kb:.1f} KB in {time.time() - t0:.1f}s",
                flush=True,
            )

            # Report exact numbers at every key_moment so captions stay 100% synced
            for km in res.get("key_moments") or []:
                idx = km["ply"]
                p = res["plies"][idx]
                lg = p["lenses"]["game"]
                l24 = p["lenses"]["2400"]
                l21 = p["lenses"]["2100"]
                played_c = next((c for c in lg["candidates"] if c["uci"] == p["uci"]), None)
                top_human = lg["candidates"][0] if lg["candidates"] else None
                print(
                    f"  [ply {idx} {km['move']}] eval={p['eval_str']} -> played={p['played_eval_str']} "
                    f"MISS(game={p['mover_elo']})={round(lg['mover_blunder_chance']*100)}% "
                    f"MISS(2400+)={round(l24['mover_blunder_chance']*100)}% "
                    f"MISS(2100)={round(l21['mover_blunder_chance']*100)}% "
                    f"p(played)={round(played_c['prob']*100) if played_c else '?'}% "
                    f"#1human={top_human['san'] if top_human else '?'}({round(top_human['prob']*100) if top_human else '?'}%) "
                    f"top_lines={len(p.get('top_lines', []))}",
                    flush=True,
                )
    finally:
        pool.close()

    _compute_end_positions(paths)
    print(f"\nAll {len(paths)} showcases re-analyzed at 1M nodes in {time.time() - t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
