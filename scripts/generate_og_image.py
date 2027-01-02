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

    move_num = (SHOWCASE_PLY // 2) + 1
    turn_label = "White to move" if side_to_move == "w" else "Black to move"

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
    background: #161512;
    font-family: "Inter Variable", "Inter", "Noto Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", "Liberation Sans", sans-serif;
    font-optical-sizing: auto;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }}
  .canvas {{
    position: relative;
    width: 1200px;
    height: 630px;
    background:
      radial-gradient(660px 520px at 78% 54%, rgba(124, 154, 184, 0.145), transparent 72%),
      radial-gradient(500px 360px at 10% 10%, rgba(255, 255, 255, 0.028), transparent 70%),
      #161512;
    display: flex;
    align-items: stretch;
    justify-content: space-between;
    padding: 50px 50px;
  }}

  /* Left copy column */
  .left {{
    width: 492px;
    height: 530px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 18px 0 12px 0;
  }}
  .brand-row {{
    display: flex;
    align-items: center;
    gap: 16px;
  }}
  .brand-mark {{
    width: 50px;
    height: 50px;
    display: flex;
    flex-shrink: 0;
    filter: drop-shadow(0 6px 16px rgba(0, 0, 0, 0.5));
  }}
  .brand-mark svg {{
    width: 50px;
    height: 50px;
    display: block;
  }}
  .brand-name {{
    font-size: 40px;
    font-weight: 800;
    letter-spacing: -0.035em;
    color: #f7f6f4;
    line-height: 1;
  }}

  .hero {{
    margin-top: -10px;
  }}
  .headline {{
    font-size: 35px;
    font-weight: 700;
    line-height: 1.22;
    letter-spacing: -0.028em;
    color: #f7f6f4;
    white-space: nowrap;
  }}
  .headline .miss-accent {{
    color: #8eb3d8;
  }}
  .subtitle {{
    margin-top: 20px;
    font-size: 20px;
    font-weight: 420;
    line-height: 1.5;
    letter-spacing: -0.012em;
    color: #b5b0a8;
  }}

  .footer-meta {{
    display: flex;
    align-items: center;
    gap: 14px;
    white-space: nowrap;
  }}
  .domain-pill {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    height: 38px;
    padding: 0 15px;
    border-radius: 9px;
    background: #252320;
    border: 1px solid #413e3a;
    color: #f2f0eb;
    font-size: 17px;
    font-weight: 650;
    letter-spacing: -0.015em;
    flex-shrink: 0;
    box-shadow:
      inset 0 1px 0 rgba(255, 255, 255, 0.06),
      0 4px 12px rgba(0, 0, 0, 0.3);
  }}
  .footer-divider {{
    width: 1px;
    height: 19px;
    background: rgba(255, 255, 255, 0.14);
    flex-shrink: 0;
  }}
  .meta-line {{
    font-size: 15px;
    font-weight: 500;
    color: #9c9890;
    letter-spacing: -0.008em;
    white-space: nowrap;
  }}
  .meta-line .dot {{
    margin: 0 7px;
    opacity: 0.55;
  }}

  /* Right preview card */
  .card {{
    width: 562px;
    height: 530px;
    background: linear-gradient(180deg, #252320 0%, #201e1b 100%);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 14px;
    padding: 18px 20px 16px 20px;
    display: flex;
    flex-direction: column;
    box-shadow:
      inset 0 1px 0 rgba(255, 255, 255, 0.06),
      0 24px 56px rgba(0, 0, 0, 0.55),
      0 4px 12px rgba(0, 0, 0, 0.32);
  }}
  .card-header {{
    display: flex;
    align-items: center;
    height: 16px;
    margin-bottom: 9px;
  }}
  .header-bars {{
    display: flex;
    gap: 9px;
    width: 93px;
    flex-shrink: 0;
  }}
  .bar-label {{
    width: 42px;
    text-align: center;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    line-height: 1;
    color: #a39f98;
  }}
  .bar-label.miss {{
    color: #8eb3d8;
  }}
  .board-context {{
    flex: 1;
    margin-left: 11px;
    text-align: right;
    font-size: 12px;
    font-weight: 500;
    color: #938f88;
    letter-spacing: 0.005em;
    font-variant-numeric: tabular-nums;
  }}
  .board-context .sep {{
    margin: 0 5px;
    opacity: 0.6;
  }}

  .board-row {{
    display: flex;
    align-items: stretch;
    gap: 11px;
  }}
  .bars {{
    display: flex;
    gap: 9px;
    flex-shrink: 0;
  }}
  .bar {{
    position: relative;
    width: 42px;
    height: 416px;
    border-radius: 4px;
    overflow: hidden;
    box-shadow: 0 3px 8px rgba(0, 0, 0, 0.35);
  }}
  .eval-bar {{
    background: #3b3834;
    border: 1px solid rgba(255, 255, 255, 0.08);
  }}
  .eval-white {{
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: {wp_white:.2f}%;
    background: #f3f2ef;
  }}
  .miss-bar {{
    background: #262420;
    border: 1px solid rgba(255, 255, 255, 0.10);
  }}
  .miss-fill {{
    position: absolute;
    left: 0;
    right: 0;
    height: {miss_pct}%;
    background: linear-gradient(180deg, #88a8c9 0%, #6d89a6 100%);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.24);
  }}
  .miss-fill.bot {{ bottom: 0; }}
  .miss-fill.top {{ top: 0; }}
  .bar-val {{
    position: absolute;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 12.5px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    z-index: 2;
  }}
  .bar-val.eval {{
    bottom: 9px;
    color: #1e1c1a;
  }}
  .bar-val.miss.bot {{
    bottom: 9px;
    color: #ffffff;
    text-shadow: 0 1px 3px rgba(0, 0, 0, 0.55);
  }}
  .bar-val.miss.top {{
    top: 9px;
    color: #ffffff;
    text-shadow: 0 1px 3px rgba(0, 0, 0, 0.55);
  }}

  .board {{
    width: 416px;
    height: 416px;
    flex-shrink: 0;
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    grid-template-rows: repeat(8, 1fr);
    border-radius: 4px;
    overflow: hidden;
    box-shadow:
      0 6px 20px rgba(0, 0, 0, 0.48),
      0 0 0 1px rgba(0, 0, 0, 0.35);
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
    margin-top: 13px;
    padding-top: 12px;
    border-top: 1px solid rgba(255, 255, 255, 0.065);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .game-title {{
    font-size: 14.5px;
    font-weight: 600;
    color: #d8d5cf;
    letter-spacing: -0.015em;
  }}
  .metrics {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .eval-badge {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    height: 29px;
    padding: 0 10px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.11);
    color: #f1f0ec;
    font-size: 13px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: 0.005em;
  }}
  .miss-badge {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    height: 29px;
    padding: 0 10px;
    border-radius: 6px;
    background: rgba(124, 154, 184, 0.17);
    border: 1px solid rgba(143, 177, 212, 0.34);
    color: #98bce0;
    font-size: 13px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: 0.005em;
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
        <div class="headline"><span class="miss-accent">MISS</span> assumes you’re human.</div>
        <div class="subtitle">Engine EVAL bar paired with<br />calibrated human MISS&nbsp;% at any Elo.</div>
      </div>

      <div class="footer-meta">
        <div class="domain-pill">twobars.org</div>
        <div class="footer-divider" aria-hidden="true"></div>
        <div class="meta-line">Free &amp; Open-Source<span class="dot">·</span>100% in your browser</div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div class="header-bars">
          <div class="bar-label">EVAL</div>
          <div class="bar-label miss">MISS</div>
        </div>
        <div class="board-context">Move {move_num}<span class="sep">·</span>{turn_label}</div>
      </div>

      <div class="board-row">
        <div class="bars">
          <div class="bar eval-bar">
            <div class="eval-white"></div>
            <div class="bar-val eval">{eval_display}</div>
          </div>
          <div class="bar miss-bar">
            <div class="miss-fill {miss_anchor_class}"></div>
            <div class="bar-val miss {miss_anchor_class}">{miss_pct}%</div>
          </div>
        </div>
        <div class="board">
          {board_html}
        </div>
      </div>

      <div class="card-footer">
        <div class="game-title">{data["showcase_title"]}</div>
        <div class="metrics">
          <span class="eval-badge">EVAL {eval_display}</span>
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
