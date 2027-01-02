"""Extract and pre-analyze the curated Lichess showcase games from the local PGN dump."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.analyzer import GameAnalyzerPool  # noqa: E402

SHOWCASES = [
    {
        "game_id": "pyRqfxay",
        "slug": "02_tightrope_hold_pyRqfxay",
        "title": "1625 Rapid · Hidden Save & Trap",
        "subtitle": "A 19-move club game showing how MISS spotlights a hidden save (11...Bd6!) and predicts an immediate blunder two moves later.",
        "highlight_ply": 21,
    },
    {
        "game_id": "iHKEq6ta",
        "slug": "03_master_razor_iHKEq6ta",
        "title": "2036 Blitz · 79% MISS & Backfire",
        "subtitle": "2000+ tactical chaos: solving a 79% MISS position (21...Nf5!) immediately hands White a 41% MISS trap on the very next move.",
        "highlight_ply": 41,
    },
]


def find_pgns(pgn_path: str, wanted: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    with open(pgn_path, encoding="utf-8", errors="replace") as f:
        buf = []
        matched_id = None
        for line in f:
            if line.startswith("[Event "):
                if matched_id and buf:
                    found[matched_id] = "".join(buf)
                    if len(found) == len(wanted):
                        break
                buf = [line]
                matched_id = None
            else:
                buf.append(line)
                if line.startswith('[Site "https://lichess.org/'):
                    gid = line.split('"')[1].rsplit("/", 1)[-1]
                    if gid in wanted:
                        matched_id = gid
        if matched_id and buf and matched_id not in found:
            found[matched_id] = "".join(buf)
    return found


def main():
    root = os.path.join(os.path.dirname(__file__), "..")
    pgn_path = os.path.join(root, "data", "lichess_2026-10_head.pgn")
    out_dir = os.path.join(root, "app", "sample_games")
    os.makedirs(out_dir, exist_ok=True)

    wanted = {s["game_id"] for s in SHOWCASES}
    pgns = find_pgns(pgn_path, wanted)
    print(f"Found {len(pgns)}/{len(wanted)} PGNs", flush=True)

    pool = GameAnalyzerPool(workers=8)
    pool.start()
    try:
        for sc in SHOWCASES:
            gid = sc["game_id"]
            if gid not in pgns:
                print(f"Skipping missing {gid}", flush=True)
                continue
            print(f"Analyzing showcase {gid} ({sc['title']})...", flush=True)
            res = pool.analyze_sync(pgns[gid])
            res["showcase_title"] = sc["title"]
            res["showcase_subtitle"] = sc["subtitle"]
            res["highlight_ply"] = min(sc["highlight_ply"], len(res["plies"]) - 1)
            res["pgn"] = pgns[gid]
            out_path = os.path.join(out_dir, f"{sc['slug']}.json")
            with open(out_path, "w") as f:
                json.dump(res, f)
            print(f"  wrote {out_path} ({len(res['plies'])} plies in {res['elapsed_sec']}s)", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
