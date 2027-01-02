#!/usr/bin/env python3
"""Generate the TwoBars OpenGraph social card (app/static/og-image.png).

Reads the real brand logo (app/static/favicon.svg), piece SVGs
(app/static/pieces.js), and showcase position data
(app/sample_games/01_wcc2026_g6_gukesh_sindarov.json, ply 36: 18...Qc8,
White to move, EVAL 0.00, 79% MISS at game Elo 2710) and renders a
1200x630 PNG via Playwright.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
FAVICON_PATH = ROOT / "app" / "static" / "favicon.svg"
PIECES_PATH = ROOT / "app" / "static" / "pieces.js"
SHOWCASE_PATH = ROOT / "app" / "sample_games" / "01_wcc2026_g6_gukesh_sindarov.json"
OUT_PATH = ROOT / "app" / "static" / "og-image.png"

SHOWCASE_PLY = 36


def load_pieces() -> dict[str, str]:
    text = PIECES_PATH.read_text(encoding="utf-8")
    m = re.search(r"window\.CHESS_PIECES_SVG\s*=\s*(\{.*\});", text, re.S)
    if not m:
        raise RuntimeError(f"Could not parse CHESS_PIECES_SVG from {PIECES_PATH}")
    return json.loads(m.group(1))


def fen_to_board(fen: str) -> list[list[str | None]]:
    rows: list[list[str | None]] = []
    for rank_str in fen.split()[0].split("/"):
        row: list[str | None] = []
        for ch in rank_str:
            if ch.isdigit():
                row.extend([None] * int(ch))
            else:
                color = "w" if ch.isupper() else "b"
                row.append(f"{color}{ch.upper()}")
        rows.append(row)
    return rows


def uci_to_rc(sq: str) -> tuple[int, int]:
    file_idx = ord(sq[0]) - ord("a")
    rank_idx = 8 - int(sq[1])
    return rank_idx, file_idx


def build_board_html(fen: str, last_move_uci: str, pieces: dict[str, str]) -> str:
    board = fen_to_board(fen)
    last_squares = {uci_to_rc(last_move_uci[:2]), uci_to_rc(last_move_uci[2:4])}
    cells: list[str] = []
    for r in range(8):
        for c in range(8):
            is_light = (r + c) % 2 == 0
            cls = ["sq", "light" if is_light else "dark"]
            if (r, c) in last_squares:
                cls.append("last-move")
            piece = board[r][c]
            inner = pieces[piece] if piece else ""
            cells.append(f'<div class="{" ".join(cls)}">{inner}</div>')
    return "\n".join(cells)


def build_html() -> str:
    data = json.loads(SHOWCASE_PATH.read_text(encoding="utf-8"))
    ply_obj = next(p for p in data["plies"] if p["ply"] == SHOWCASE_PLY)
    prev_ply = next(p for p in data["plies"] if p["ply"] == SHOWCASE_PLY - 1)

    fen = ply_obj["fen"]
    last_move_uci = prev_ply["uci"]
    wp_white = float(ply_obj["wp_white"])
    eval_display = ply_obj["eval_str"].lstrip("+")
    miss_prob = float(ply_obj["lenses"]["game"]["mover_blunder_chance"])
    miss_pct = round(miss_prob * 100)
    side_to_move = fen.split()[1]  # 'w' -> bottom-up, 'b' -> top-down
    miss_anchor_class = "bot" if side_to_move == "w" else "top"

    favicon_svg = FAVICON_PATH.read_text(encoding="utf-8").strip()
    pieces = load_pieces()
    board_html = build_board_html(fen, last_move_uci, pieces)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px;
    height: 630px;
    overflow: hidden;
    background: #191815;
    font-family: "Liberation Sans", Arial, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  .canvas {{
    position: relative;
    width: 1200px;
    height: 630px;
    background:
      radial-gradient(620px 440px at 94% 96%, rgba(124, 154, 184, 0.14), transparent 70%),
      radial-gradient(480px 360px at 6% 8%, rgba(255, 255, 255, 0.025), transparent 70%),
      #191815;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 56px 54px;
  }}

  /* Left copy column */
  .left {{
    width: 492px;
    height: 516px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 22px 0 24px 0;
  }}
  .brand-row {{
    display: flex;
    align-items: center;
    gap: 17px;
  }}
  .brand-mark {{
    width: 52px;
    height: 52px;
    display: flex;
    filter: drop-shadow(0 6px 16px rgba(0, 0, 0, 0.45));
  }}
  .brand-mark svg {{
    width: 52px;
    height: 52px;
    display: block;
  }}
  .brand-name {{
    font-size: 42px;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #f5f5f3;
    line-height: 1;
  }}

  .hero {{
    margin-top: -12px;
  }}
  .headline {{
    font-size: 35px;
    font-weight: 700;
    line-height: 1.24;
    letter-spacing: -0.025em;
    color: #f5f5f3;
    white-space: nowrap;
  }}
  .headline .miss-accent {{
    color: #8fb1d4;
  }}
  .subtitle {{
    margin-top: 22px;
    font-size: 19px;
    font-weight: 400;
    line-height: 1.5;
    letter-spacing: -0.005em;
    color: #a6a39d;
    max-width: 468px;
  }}

  .footer-meta {{
    display: flex;
    flex-direction: column;
    gap: 15px;
    align-items: flex-start;
  }}
  .domain-pill {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    height: 40px;
    padding: 0 18px;
    border-radius: 8px;
    background: #262421;
    border: 1px solid #3c3a37;
    color: #e6e4e0;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.01em;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
  }}
  .meta-line {{
    font-size: 16px;
    font-weight: 500;
    color: #7a7772;
    letter-spacing: 0.005em;
  }}
  .meta-line .dot {{
    margin: 0 8px;
    opacity: 0.7;
  }}

  /* Right preview card */
  .card {{
    width: 564px;
    height: 516px;
    background: #23211e;
    border: 1px solid #3b3834;
    border-radius: 14px;
    padding: 20px 21px 18px 20px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 20px 44px rgba(0, 0, 0, 0.45);
  }}
  .board-row {{
    display: flex;
    align-items: flex-end;
    gap: 12px;
  }}
  .bars {{
    display: flex;
    gap: 10px;
    align-items: flex-end;
  }}
  .bar-col {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 9px;
  }}
  .bar-label {{
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    line-height: 1;
    color: #9e9b95;
  }}
  .bar-label.miss {{
    color: #8fb1d4;
  }}
  .bar {{
    position: relative;
    width: 42px;
    height: 416px;
    border-radius: 3px;
    overflow: hidden;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3);
  }}
  .eval-bar {{
    background: #3f3c38;
    border: 1px solid rgba(255, 255, 255, 0.08);
  }}
  .eval-white {{
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: {wp_white:.2f}%;
    background: #f0f0ed;
  }}
  .miss-bar {{
    background: #2b2926;
    border: 1px solid rgba(255, 255, 255, 0.10);
  }}
  .miss-fill {{
    position: absolute;
    left: 0;
    right: 0;
    height: {miss_pct}%;
    background: linear-gradient(180deg, #86a3c2 0%, #6f89a5 100%);
  }}
  .miss-fill.bot {{ bottom: 0; }}
  .miss-fill.top {{ top: 0; }}
  .bar-val {{
    position: absolute;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 12px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    z-index: 2;
  }}
  .bar-val.eval {{
    bottom: 9px;
    color: #24221f;
  }}
  .bar-val.miss.bot {{
    bottom: 9px;
    color: #ffffff;
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.65);
  }}
  .bar-val.miss.top {{
    top: 9px;
    color: #ffffff;
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.65);
  }}

  .board {{
    width: 416px;
    height: 416px;
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    grid-template-rows: repeat(8, 1fr);
    border-radius: 3px;
    overflow: hidden;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
  }}
  .sq {{
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .sq.light {{ background: #f0d9b5; }}
  .sq.dark {{ background: #b58863; }}
  .sq.light.last-move {{ background: #cdd26a; }}
  .sq.dark.last-move {{ background: #aaa23a; }}
  .sq svg {{
    width: 92%;
    height: 92%;
    display: block;
  }}

  .card-footer {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-top: 2px;
  }}
  .game-title {{
    font-size: 15.5px;
    font-weight: 700;
    color: #d6d3ce;
    letter-spacing: -0.01em;
  }}
  .metrics {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .eval-text {{
    font-size: 14.5px;
    font-weight: 700;
    color: #f0f0ed;
    font-variant-numeric: tabular-nums;
  }}
  .miss-badge {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 4px 9px;
    border-radius: 5px;
    background: rgba(124, 154, 184, 0.16);
    border: 1px solid rgba(143, 177, 212, 0.25);
    color: #8fb1d4;
    font-size: 13.5px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: 0.01em;
  }}
</style>
</head>
<body>
  <div class="canvas">
    <div class="left">
      <div class="brand-row">
        <div class="brand-mark">{favicon_svg}</div>
        <div class="brand-name">TwoBars</div>
      </div>

      <div class="hero">
        <div class="headline">EVAL assumes perfection.</div>
        <div class="headline"><span class="miss-accent">MISS</span> assumes you're human.</div>
        <div class="subtitle">Stockfish's EVAL bar paired with calibrated human MISS % at any Elo — 100% in your browser.</div>
      </div>

      <div class="footer-meta">
        <div class="domain-pill">twobars.org</div>
        <div class="meta-line">Stockfish 19 + Maia-3<span class="dot">·</span>Free &amp; Open-Source</div>
      </div>
    </div>

    <div class="card">
      <div class="board-row">
        <div class="bars">
          <div class="bar-col">
            <div class="bar-label">EVAL</div>
            <div class="bar eval-bar">
              <div class="eval-white"></div>
              <div class="bar-val eval">{eval_display}</div>
            </div>
          </div>
          <div class="bar-col">
            <div class="bar-label miss">MISS</div>
            <div class="bar miss-bar">
              <div class="miss-fill {miss_anchor_class}"></div>
              <div class="bar-val miss {miss_anchor_class}">{miss_pct}%</div>
            </div>
          </div>
        </div>
        <div class="board">
          {board_html}
        </div>
      </div>

      <div class="card-footer">
        <div class="game-title">{data["showcase_title"]}</div>
        <div class="metrics">
          <span class="eval-text">EVAL {eval_display}</span>
          <span class="miss-badge">{miss_pct}% MISS</span>
        </div>
      </div>
    </div>
  </div>
</body>
</html>
"""


def main() -> None:
    html = build_html()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1200, "height": 630}, device_scale_factor=1)
        page.set_content(html, wait_until="load")
        page.screenshot(path=str(OUT_PATH), full_page=False)
        browser.close()
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
