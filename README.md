# TwoBars — EVAL + MISS Chess Analysis

> *EVAL assumes perfection. MISS assumes you're human.*

Minimalist, Lichess-dark-mode chess analysis pairing Stockfish's objective **EVAL** bar with a calibrated **MISS** bar (`0–100%` chance a human at a chosen Lichess Elo drops `≥10%` win probability on the move)—running **100% client-side in your browser** (`Stockfish 19 Lite` WASM + `Maia-3 5M` ONNX) with zero login, zero paywall, and zero server cost.

- **Live Web App (Zero Setup, 100% In-Browser):** [https://twobars.org](https://twobars.org) *(also `2bars.org`; static GitHub Pages deploy from `/docs`, supporting shareable deep links like `?game=01_wcc2026_g6_gukesh_sindarov&ply=36&lens=2400`)*.
- **Optional Local Server (Native Stockfish 19 + Maia-3 23M):** `docker compose up` → open `http://127.0.0.1:8765`.

## Key Features

- **Twin Bars (`EVAL` + `MISS`):** Objective Stockfish score beside calibrated single-move human blunder/mistake probability (`P(win% drop ≥ 10%)`, showing `—` when win chance is already `<10%` / worse than `−5.95` or `≤1` legal move).
- **100% In-Browser Live Analysis:** Import any **Lichess game URL/ID**, paste raw **PGN** or a **FEN** position, play moves directly on a scratch board, or explore live variations with **Top-N lines (`Top 3` / `Top 5` / `Top 8`)** pairing each candidate move's `EVAL` with the opponent's `MISS AFTER`.
- **On-Device Full-Game Analysis:** Decoupled 4-preset search depth selector (`Fast 100k` / `Balanced 200k` / `Deep 500k` / `Max 1M` nodes) with device-calibrated ETAs, full EVAL & MISS timeline, and a 6-row MISS-based Game Summary.
- **8 Rating Lenses:** Switch instantaneously between `Game Elo` and `600, 900, 1200, 1500, 1800, 2100, 2400+` Elo.
- **4 Curated Showcases (Precomputed at 1M Nodes + Maia-3 23M):**
  1. `WCC 2026 G5 · Sindarov–Gukesh` (`1-0`)
  2. `WCC 2026 G6 · Gukesh–Sindarov` (`0-1`)
  3. `WCC 2026 G13 · Sindarov–Gukesh` (`1/2-1/2`)
  4. `Lichess Rapid · Dr_Pablo` (`Dr_Pablo` vs. `di1983`, `1/2-1/2` stalemate)

## Verified Findings

1. **Combining human move probabilities with engine MultiPV (`Maia × Stockfish`) predicts human errors far better than any engine-only metric:**
   - **Phase 0 Equal positions (`n = 2,400`, `2,125` games, `|eval| ≤ 0.50`):**
     - `blunder_mass` ($P_{\text{Maia}}(\Delta\text{win\%} \ge 10\%)$): **ROC-AUC = 0.880** (95% game-cluster CI `0.862–0.895`; **0.859** on independent Lichess server `[%eval]`; **3.3%** vs. **76.7%** blunder rate across extreme deciles).
     - `exp_loss` ($\sum_m P_{\text{Maia}}(m)\,\Delta\text{win\%}(m)$): **ROC-AUC = 0.861** (**0.860** independent Lichess), **Spearman $\rho = 0.521$**.
     - Engine-only narrowness (`margin5` `0.700`, `only_move` `0.536`) fails on forced recaptures where Stockfish sees 1 move while 99%+ of humans play it effortlessly.
   - **Check 2 Winning conversion (`+1..+3`, `n = 800` stratified / `1,200` total) & High-Elo (`2200+`, `n = 1,000` equal):**
     - On independent Lichess server `[%eval]`, `blunder_mass` / `exp_loss` achieve **0.780 / 0.777** on winning conversion (vs. `0.651` for `margin5`) and **0.856 / 0.841** at `2400+` equal.
     - Higher `exp_loss` significantly lowers actual conversion scores in `+1..+3` positions even after controlling for `elo_diff`, `mover_elo`, and `wp_best` via OLS (**`t = -3.64`**).
2. **Stage 2 Publication-Grade Maia-3 Calibration (`results/v2_calibration_report.md`, `n = 7,314` active unique players):**
   - Upgraded from **Maia-2 (`534 MB`)** to **Maia-3 `23M` with true 8-ply board history (`92 MB`, 6× smaller, native `600–2600` Elo)**, evaluated on **`7,314` unique-player positions** (`0` overlap with Phase 0 / Check 2) across **7 Elo tiers × 5 eval regimes (`-5.95` to `+8.00`) + Classical + `<20s` clock scrambles + early openings (`ply 0–11`)**, using a strict player-disjoint **70/30 Train vs. Untouched Test** split against **independent Lichess server `[%eval]`**:
   - **Untouched Held-Out Test (`n = 2,036` unique players):**
     - **Calibrated Maia-3 `23M` (8-ply, showcases):** **ROC-AUC = `0.8708`** (95% CI `0.8518–0.8878`, up from `0.838` with Maia-2; **`0.9357`** on equal positions; **`0.8637`** on `+3..+8` big winning; **`0.8769`** on `-5.95..-3` desperate), **Brier = `0.1019`**, **ECE = `0.0256`**, Top-1 move `55.30%`.
     - **Calibrated Maia-3 `5M` (8-ply, browser live):** **ROC-AUC = `0.8645`** (95% CI `0.8460–0.8826`), **Brier = `0.1036`**, **ECE = `0.0185`**, Top-1 move `53.73%`.
     - **Every single Elo tier (`<1100` through `2400+`)** calibrates within its 95% confidence interval of zero bias (no Boltzmann tilt hack required).
     - **Early openings (`ply 0–11`, `n = 492`, zero opening book):** **`0.9234` AUC** and **`+0.5 pp` bias** (`ply 0–5`: `0.9367` AUC, eliminating Maia-2's early-opening OOD artifact natively).
     - **Clean negative ablations (Train 5-fold CV):** Adding Maia-3's native WDL/Ponder heads (`0.8519 → 0.8518` AUC) or Clock/Increment (`0.8519 → 0.8519` AUC, `0.1089 → 0.1089` Brier) adds zero lift over the clean positional model.
3. **Engine depth vs. latency sweet spot (`300k` nodes / `MAIA_MASS = 0.96`):**
   - Benchmarked across `420` stratified positions against independent Lichess `[%eval]` and a decoupled 1M-node Stockfish reference (`median depth 21`): upgrading from `150k / 0.90` (`0.789` Lichess AUC, `0.787` 1M-SF AUC) to **`300k / 0.96`** captures essentially the entire accuracy gain (**`0.814`** Lichess AUC, **`0.816`** 1M-SF AUC, halving un-evaluated tail mass `4.8% → 2.4%`) at ~10–14s per full 60-ply game, whereas `500k` doubles latency for zero Lichess AUC gain (`0.808`).
4. **Refuted / deferred hypotheses:**
   - **WDL "structural decisiveness"** was confounded by game phase: piece count alone (`n_pieces`, AUC `0.760`) and `-ply` (`0.758`) beat Lc0/Stockfish WDL sharpness (`0.717–0.741`) on Phase 0's 3.8%-draw sample, adding `≤ 0` GroupCV lift over `n_pieces + ply + elo` (`0.765`).
   - **PV-1 opponent burden (`p1_exp_loss`)** is not statistically significant (`t = +1.16`) because humans play Stockfish's exact `pv[0]` only `32.6%` of the time, whereas the mover's immediate `p0_exp_loss` significantly shifts game score (`t = -4.07`).

## Repository Layout

- `src/sample_positions.py`, `src/compute_metrics.py`, `src/lc0_wdl.py`, `src/evaluate.py` — Phase-0 benchmark (`results/phase0_report.md`).
- `src/check_thresholds_and_horizons.py` — Check 1: multi-threshold & 1–3 move horizons (`results/check1_thresholds_horizons.md`).
- `src/sample_check2.py`, `src/evaluate_check2.py` — Check 2: winning conversion & `2200+` (`results/check2_report.md`).
- `src/sample_calibration.py`, `src/compute_calibration_data.py`, `src/fit_calibration.py` — Stage 1 Maia-2 calibration & depth ablation (`results/calibration_report.md`).
- `src/sample_v2.py`, `src/compute_v2.py`, `src/fit_v2.py` — Stage 2 7,314-player Maia-3 calibration & untouched held-out evaluation (`results/v2_calibration_report.md`, `results/v2_calibration_params.json`, `results/v2_diagnostics.png`).
- `app/` — Frontend (`static/`), curated 1M-node showcases (`sample_games/`), and optional local FastAPI + Stockfish 19 + Maia-3 (`23M`) server (`server.py`, `analyzer.py`).
- `docs/` & `scripts/build_static_demo.py` — Zero-cost static GitHub Pages build (`index.html`, `CNAME`, `.nojekyll`, `static/`, `samples/`).
- `Dockerfile` & `docker-compose.yml` — One-command containerized local app setup.
- `scripts/precompute_showcases_max.py`, `scripts/export_browser_engine.py`, `scripts/generate_og_image.py` — Offline 1M-node showcase precomputation, browser WASM/ONNX export, and OpenGraph card generation.
- `tests/test_app.py` & `pyproject.toml` — Dependency specification and regression test suite.

## Running TwoBars Locally

You can use **TwoBars** directly in your browser at **[twobars.org](https://twobars.org)** with no installation. To run locally with the optional native Python backend:

**Option A — Docker (includes native Stockfish 19 + Maia-3 23M):**
```bash
git clone https://github.com/pablo-am/twobars.git && cd twobars
docker compose up
```

**Option B — Local Python (`>=3.11`, requires `stockfish` on `PATH`):**
```bash
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/uvicorn app.server:app --host 127.0.0.1 --port 8765
```

Then open `http://127.0.0.1:8765`. After editing files under `app/static/` or `app/sample_games/`, rebuild the static site with:
```bash
python3 scripts/build_static_demo.py
```

## Tests & Reproducing the Study

```bash
# Run unit & FastAPI regression tests
.venv/bin/python -m unittest discover -s tests -v

# Reproduce the Stage 2 7,314-player Maia-3 calibration & held-out benchmark
.venv/bin/python src/sample_v2.py data/lichess_2026-10_head.pgn data/v2_positions.jsonl
.venv/bin/python src/compute_v2.py data/v2_positions.jsonl data/v2_metrics.jsonl --workers 10
.venv/bin/python src/fit_v2.py --data data/v2_metrics.jsonl --out results
```

## License & Acknowledgments

- Licensed under **GNU AGPL-3.0** ([LICENSE](LICENSE)), matching **Maia-3** (`CSSLab/maia3`, University of Toronto CSSLab).
- Powered by **Stockfish** (GPLv3, invoked as an external UCI binary / WASM), **Maia-3 / Chessformer** (`arXiv:2605.19091`), **Lichess** open game data (`CC0`), and Colin M.L. Burnett's **cburnett** SVG piece set (`GPLv2+`, via `lichess-org/lila`).
