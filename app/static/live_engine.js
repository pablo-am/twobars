/* In-Browser Live Chess Analysis Engine: Stockfish 19 Lite (WASM) + Maia-3 5M (ONNX)
 * Runs 100% client-side with zero server cost (works identically on GitHub Pages and localhost).
 */
import { Chess } from "./engine/chess.js";

const LENSES = ["game", "600", "900", "1200", "1500", "1800", "2100", "2400"];
const PRESET_ELOS = [600, 900, 1200, 1500, 1800, 2100, 2400];
const BLUNDER_THRESHOLD = 10.0;

// Stage 2 monotonic calibration constants for Maia-3 5M (`results/v2_calibration_params.json`,
// untouched held-out test n=2,036 unique players: ROC-AUC 0.8645, Brier 0.1036, ECE 0.0185).
const CAL_5M = {
  intercept: -2.401536,
  logit_bm: 0.444345,
  log1p_el: 0.750345,
  elo_scaled: -0.072172,
  elo_hi: -0.472383,
  wp_win: -0.568798,
  wp_win_mid: 0.345071,
  wp_def: 0.072542,
  wp_def_mid: 0.195917,
  is_blitz: 0.103647,
  is_classical: 0.098746,
};

// Tuning presets for responsive browser latency vs. deeper endgame precision
export const SEARCH_PRESETS = {
  fast:     { label: "100k nodes", nodesMain: 100_000,   nodesAux: 25_000,  nodesChildMain: 50_000,  nodesChildAux: 15_000 },
  balanced: { label: "200k nodes", nodesMain: 200_000,   nodesAux: 50_000,  nodesChildMain: 90_000,  nodesChildAux: 25_000 },
  deep:     { label: "500k nodes", nodesMain: 500_000,   nodesAux: 100_000, nodesChildMain: 180_000, nodesChildAux: 45_000 },
  max:      { label: "1M nodes",   nodesMain: 1_000_000, nodesAux: 180_000, nodesChildMain: 300_000, nodesChildAux: 70_000 },
};

const NODES_MAIN = SEARCH_PRESETS.balanced.nodesMain;
const NODES_AUX = SEARCH_PRESETS.balanced.nodesAux;
const NODES_CHILD_MAIN = SEARCH_PRESETS.balanced.nodesChildMain;
const NODES_CHILD_AUX = SEARCH_PRESETS.balanced.nodesChildAux;
const MULTIPV_MAIN = 8;
const MULTIPV_CHILD = 6;
const MAIA_MASS = 0.94;
const MAIA_MIN_P = 0.015;
const MAX_OPP_MISS_CANDIDATES = 5;

function resolveStaticBase() {
  return new URL("./", import.meta.url).href;
}

// ---------------------------------------------------------------------------
// Chess / Calibration Math (mirrors app/analyzer.py)
// ---------------------------------------------------------------------------

export function winPctFromScore(scoreType, scoreVal) {
  if (scoreType === "mate") {
    return scoreVal > 0 ? 100.0 : 0.0;
  }
  const cp = Math.max(-1000, Math.min(1000, scoreVal));
  return 50.0 + 50.0 * (2.0 / (1.0 + Math.exp(-0.00368208 * cp)) - 1.0);
}

export function formatEvalWhite(scoreType, scoreValMover, moverIsWhite) {
  const signed = moverIsWhite ? scoreValMover : -scoreValMover;
  if (scoreType === "mate") {
    if (signed === 0) return { evalStr: "#", cpWhite: null };
    return {
      evalStr: signed > 0 ? `+M${signed}` : `-M${Math.abs(signed)}`,
      cpWhite: signed > 0 ? 10000 : -10000,
    };
  }
  if (signed === 0) return { evalStr: "0.00", cpWhite: 0 };
  const val = signed / 100.0;
  const absStr = Math.abs(val).toFixed(2);
  if (absStr === "0.00") return { evalStr: "0.00", cpWhite: 0 };
  return { evalStr: `${signed > 0 ? "+" : "-"}${absStr}`, cpWhite: signed };
}

export function evalStrFromWpWhite(wpWhite) {
  const w = Math.min(99.5, Math.max(0.5, wpWhite));
  const cp = -Math.log(100.0 / w - 1.0) / 0.00368208;
  if (Math.abs(cp) < 0.5) return "0.00";
  const absStr = Math.abs(cp / 100.0).toFixed(2);
  if (absStr === "0.00") return "0.00";
  return `${cp > 0 ? "+" : "-"}${absStr}`;
}

export function calibrateMissProb5M(bmRaw, elRaw, elo, wpBest, tc, nLegal = 20) {
  if (nLegal <= 1 || wpBest < BLUNDER_THRESHOLD) return 0.0;
  const pClip = Math.min(0.995, Math.max(0.005, bmRaw));
  const logitBm = Math.log(pClip / (1.0 - pClip));
  const logEl = Math.log1p(Math.min(100.0, Math.max(0.0, elRaw)));

  const eloClamped = Math.min(2800.0, Math.max(600.0, Number(elo)));
  const eloScaled = (eloClamped - 1600.0) / 400.0;
  const eloHi = Math.max(0.0, eloClamped - 2100.0) / 400.0;

  const wpWin = Math.min(1.0, Math.max(0.0, (wpBest - 50.0) / 40.0));
  const wpWinMid = 4.0 * wpWin * (1.0 - wpWin);
  const wpDef = Math.min(1.0, Math.max(0.0, (50.0 - wpBest) / 40.0));
  const wpDefMid = 4.0 * wpDef * (1.0 - wpDef);

  const isBlitz = tc === "blitz" ? 1.0 : 0.0;
  const isClassical = tc === "classical" ? 1.0 : 0.0;

  let z =
    CAL_5M.intercept +
    CAL_5M.logit_bm * logitBm +
    CAL_5M.log1p_el * logEl +
    CAL_5M.elo_scaled * eloScaled +
    CAL_5M.elo_hi * eloHi +
    CAL_5M.wp_win * wpWin +
    CAL_5M.wp_win_mid * wpWinMid +
    CAL_5M.wp_def * wpDef +
    CAL_5M.wp_def_mid * wpDefMid +
    CAL_5M.is_blitz * isBlitz +
    CAL_5M.is_classical * isClassical;
  z = Math.max(-25.0, Math.min(25.0, z));
  return 1.0 / (1.0 + Math.exp(-z));
}

function tcCategory(tcStr) {
  if (tcStr && tcStr.includes("+")) {
    const parts = tcStr.split("+").map(Number);
    if (parts.length === 2 && !Number.isNaN(parts[0]) && !Number.isNaN(parts[1])) {
      const est = parts[0] + 40 * parts[1];
      if (est < 480) return "blitz";
      if (est >= 1500) return "classical";
    }
  }
  return "rapid";
}

function moveToUci(m) {
  return m.from + m.to + (m.promotion || "");
}

function applyUci(chess, uci) {
  return chess.move({
    from: uci.slice(0, 2),
    to: uci.slice(2, 4),
    promotion: uci.length === 5 ? uci[4] : undefined,
  });
}

function buildBoardAndHistory(initialFen, movesUci) {
  const chess = new Chess(initialFen);
  const fens = [chess.fen()];
  for (const u of movesUci) {
    const res = applyUci(chess, u);
    if (!res) throw new Error(`Illegal UCI move ${u} from ${chess.fen()}`);
    fens.push(chess.fen());
  }
  const historyFens = fens.slice(-8);
  return { chess, historyFens, allFens: fens };
}

function fenPositionKey(fen) {
  return String(fen || "").split(" ").slice(0, 4).join(" ");
}

function getRepetitionCount(chess, allFens) {
  if (typeof chess._getPositionCount === "function" && chess._hash !== undefined) {
    return chess._getPositionCount(chess._hash);
  }
  const key = fenPositionKey(chess.fen());
  let count = 0;
  for (const f of allFens || []) {
    if (fenPositionKey(f) === key) count += 1;
  }
  return count;
}

/**
 * OTB-aware draw & terminal state detection:
 * - Tier 1 (automatic in all rulesets — FIDE OTB + online): checkmate, stalemate,
 *   insufficient material, 5-fold repetition, 75-move rule.
 * - Tier 2 (claimable OTB / automatic online):
 *   * 50-move rule (halfmove >= 100): always short-circuited before Stockfish (objective
 *     best-play eval is +0.00, and halfmove >= 100 crashes Stockfish 19 Lite WASM).
 *   * 3-fold repetition: short-circuited when no next move is played (game end, scratch/
 *     variation tip, or MISS AFTER child); skipped mid-game if an OTB PGN continued past it.
 */
export function getDrawStatus(chess, allFens = null, hasNextPlayedMove = false) {
  if (chess.isCheckmate()) return { reason: "checkmate", isMate: true };
  if (chess.isStalemate()) return { reason: "stalemate", isMate: false };
  if (chess.isInsufficientMaterial()) return { reason: "insufficient", isMate: false };
  const repCount = getRepetitionCount(chess, allFens);
  if (repCount >= 5) return { reason: "fivefold", isMate: false };
  const halfMoves = Number(chess.fen().split(" ")[4]) || 0;
  if (halfMoves >= 150) return { reason: "seventy_five_move", isMate: false };
  if (halfMoves >= 100 || (typeof chess.isDrawByFiftyMoves === "function" && chess.isDrawByFiftyMoves())) {
    return { reason: hasNextPlayedMove ? "fifty_move_claimable" : "fifty_move", isMate: false };
  }
  if (!hasNextPlayedMove && (repCount >= 3 || chess.isThreefoldRepetition())) {
    return { reason: "threefold", isMate: false };
  }
  return null;
}

function parsePgnClockSeconds(commentText) {
  if (!commentText) return null;
  const hms = /\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]/.exec(commentText);
  if (hms) return Number(hms[1]) * 3600 + Number(hms[2]) * 60 + Number(hms[3]);
  const ms = /\[%clk\s+(\d+):(\d+(?:\.\d+)?)\]/.exec(commentText);
  if (ms) return Number(ms[1]) * 60 + Number(ms[2]);
  return null;
}

const FIGURINE_MAP = {
  "♔": "K", "♕": "Q", "♖": "R", "♗": "B", "♘": "N", "♙": "",
  "♚": "K", "♛": "Q", "♜": "R", "♝": "B", "♞": "N", "♟": "",
};
const TERMINATION_MARKERS = new Set(["1-0", "0-1", "1/2-1/2", "½-½", "*"]);
const STANDALONE_ANNOTATIONS = new Set([
  "!", "?", "!!", "??", "!?", "?!", "±", "∓", "+=", "=+", "∞", "=", "e.p.", "e.p",
]);

/**
 * Tolerant single-pass mainline PGN scanner that handles real-world annotated PGNs:
 * Lichess computer analysis (multiple adjacent `{ ... } { ... }` comments, inline
 * RAV variations `( ... )` with comments containing parens, `?!`/`?`/`??` glyphs,
 * `[%eval ...]` / `[%clk ...]`), Lichess studies, Chess.com exports, NAGs (`$1`),
 * `%` escape lines, `;` comments, escaped header quotes, and figurine/0-0 SAN.
 */
export function parsePgnMainline(rawPgn) {
  const normalized = String(rawPgn || "")
    .replace(/^\uFEFF/, "")
    .replace(/\r\n?/g, "\n")
    .replace(/\u00A0/g, " ")
    .replace(/^%[^\n]*(?:\n|$)/gm, "\n");

  const headers = {};
  const len = normalized.length;
  let pos = 0;

  // 1. Parse leading header tag pairs: [TagName "Value"]
  while (pos < len) {
    while (pos < len && /\s/.test(normalized[pos])) pos++;
    if (pos < len && normalized[pos] === ";") {
      while (pos < len && normalized[pos] !== "\n") pos++;
      continue;
    }
    if (pos >= len || normalized[pos] !== "[") break;

    const start = pos;
    pos++; // skip '['
    while (pos < len && (normalized[pos] === " " || normalized[pos] === "\t")) pos++;
    const nameStart = pos;
    while (pos < len && /[A-Za-z0-9_-]/.test(normalized[pos])) pos++;
    const tagName = normalized.slice(nameStart, pos);
    while (pos < len && (normalized[pos] === " " || normalized[pos] === "\t")) pos++;
    if (!tagName || pos >= len || normalized[pos] !== '"') {
      pos = start;
      break;
    }
    pos++; // skip opening '"'
    let tagVal = "";
    let closedQuote = false;
    while (pos < len) {
      const c = normalized[pos];
      if (c === "\\" && pos + 1 < len) {
        tagVal += normalized[pos + 1];
        pos += 2;
      } else if (c === '"') {
        pos++;
        closedQuote = true;
        break;
      } else if (c === "\n") {
        break;
      } else {
        tagVal += c;
        pos++;
      }
    }
    while (pos < len && (normalized[pos] === " " || normalized[pos] === "\t")) pos++;
    if (!closedQuote || pos >= len || normalized[pos] !== "]") {
      pos = start;
      break;
    }
    pos++; // skip ']'
    headers[tagName] = tagVal;
  }

  // 2. Scan movetext (single-pass; respects `{...}` inside `(...)` and adjacent comments)
  const moves = [];
  let variationDepth = 0;
  let resultMarker = null;

  while (pos < len) {
    const ch = normalized[pos];
    if (/\s/.test(ch)) {
      pos++;
      continue;
    }
    if (ch === "{") {
      const end = normalized.indexOf("}", pos + 1);
      const commentBody = end === -1 ? normalized.slice(pos + 1) : normalized.slice(pos + 1, end);
      pos = end === -1 ? len : end + 1;
      if (variationDepth === 0 && moves.length > 0) {
        const clk = parsePgnClockSeconds(commentBody);
        if (clk !== null) moves[moves.length - 1].clockSec = clk;
      }
      continue;
    }
    if (ch === ";") {
      const nl = normalized.indexOf("\n", pos + 1);
      pos = nl === -1 ? len : nl + 1;
      continue;
    }
    if (ch === "(") {
      variationDepth++;
      pos++;
      continue;
    }
    if (ch === ")") {
      if (variationDepth > 0) variationDepth--;
      pos++;
      continue;
    }
    if (variationDepth > 0) {
      pos++;
      continue;
    }

    // Stop cleanly if a second game's headers begin after moves from the first game
    if (ch === "[" && moves.length > 0 && /^\[[A-Za-z0-9_-]+\s+"/.test(normalized.slice(pos, pos + 64))) {
      break;
    }

    const tokStart = pos;
    while (pos < len && !/[\s{};()]/.test(normalized[pos])) pos++;
    let tok = normalized.slice(tokStart, pos);
    if (!tok) continue;

    if (TERMINATION_MARKERS.has(tok)) {
      resultMarker = tok === "½-½" ? "1/2-1/2" : tok;
      break;
    }
    if (/^\$\d+$/.test(tok) || STANDALONE_ANNOTATIONS.has(tok) || /^\d*\.+$/.test(tok)) {
      continue;
    }

    // Strip any glued move-number prefix (e.g. "1.e4", "12...Nc6?")
    tok = tok.replace(/^\d*\.+/, "");
    if (!tok) continue;
    if (TERMINATION_MARKERS.has(tok)) {
      resultMarker = tok === "½-½" ? "1/2-1/2" : tok;
      break;
    }

    // Strip trailing suffix annotations (!, ?, !!, ??, !?, ?!) or glued NAGs ($1)
    tok = tok.replace(/(?:[!?]+|\$\d+)+$/, "");
    tok = tok
      .replace(/[♔♕♖♗♘♙♚♛♜♝♞♟]/g, (c) => FIGURINE_MAP[c] || "")
      .replace(/[–—−]/g, "-");
    if (/^0-0-0([+#]?)$/.test(tok)) tok = "O-O-O" + tok.slice(5);
    else if (/^0-0([+#]?)$/.test(tok)) tok = "O-O" + tok.slice(3);

    if (!tok || STANDALONE_ANNOTATIONS.has(tok) || /^\$\d+$/.test(tok)) continue;
    moves.push({ san: tok, clockSec: null });
  }

  return { headers, moves, resultMarker };
}

// ---------------------------------------------------------------------------
// Stockfish 19 Lite WASM Web Worker Client (strictly serialized UCI queue)
// ---------------------------------------------------------------------------

class StockfishClient {
  constructor(engineBase, onStatus) {
    this.engineBase = engineBase;
    this.onStatus = onStatus || (() => {});
    this.worker = null;
    this.readyPromise = null;
    this._tail = Promise.resolve();
    this._activeHandler = null;
    this._activeReject = null;
    this.measuredNps = null;
    this.measuredMainNps = null;
    this.measuredAuxNps = null;
  }

  ensureReady() {
    if (this.readyPromise) return this.readyPromise;
    this.readyPromise = new Promise((resolve, reject) => {
      this.onStatus({ status: "loading_sf", message: "Loading Stockfish 19 Lite..." });
      const w = new Worker(this.engineBase + "stockfish-19-lite-single.js");
      this.worker = w;
      let uciOk = false;

      const onError = (err) => {
        const msg = `Stockfish worker error: ${(err && err.message) || err || "unknown error"}`;
        const activeRej = this._activeReject;
        this._activeHandler = null;
        this._activeReject = null;
        try { w.terminate(); } catch {}
        if (this.worker === w) {
          this.worker = null;
          this.readyPromise = null;
        }
        if (!uciOk) reject(new Error(msg));
        if (activeRej) activeRej(new Error(msg));
      };
      w.onerror = onError;

      w.onmessage = (ev) => {
        const line = typeof ev.data === "string" ? ev.data : String(ev.data || "");
        if (!uciOk) {
          if (line.trim() === "uciok") {
            uciOk = true;
            w.postMessage("setoption name Hash value 32");
            w.postMessage("isready");
          }
          return;
        }
        if (this._activeHandler) {
          this._activeHandler(line);
        } else if (line.trim() === "readyok") {
          this.onStatus({ status: "sf_ready", message: "Stockfish 19 Lite ready" });
          resolve();
        }
      };
      w.postMessage("uci");
    });
    return this.readyPromise;
  }

  /**
   * Queue a single Stockfish UCI search. Never overlaps UCI searches even if aborted;
   * aborting sends `stop` and waits cleanly for `bestmove` before releasing the queue.
   */
  search({ initialFen, movesUci, nodes, multipv = 1, clearHash = true, onProgress, signal }) {
    const run = async () => {
      await this.ensureReady();
      if (signal && signal.aborted) return null;

      const w = this.worker;
      if (!w) return null;
      return new Promise((resolve, reject) => {
        const byDepth = new Map();
        let lastProgressDepth = 0;
        let lastNodes = 0;
        let stopped = false;
        let tStart = 0;

        const collectUniqueLines = () => {
          const depths = Array.from(byDepth.keys()).sort((a, b) => b - a);
          const seenMoves = new Set();
          const out = [];
          for (const d of depths) {
            const mpvMap = byDepth.get(d);
            const entries = Array.from(mpvMap.values()).sort((a, b) => a.multipv - b.multipv);
            for (const item of entries) {
              const mv = item.pv[0];
              if (seenMoves.has(mv)) continue;
              seenMoves.add(mv);
              out.push(item);
              if (out.length >= multipv) return out;
            }
          }
          return out;
        };

        const onAbort = () => {
          if (!stopped) {
            stopped = true;
            try { w.postMessage("stop"); } catch {}
          }
        };
        if (signal) signal.addEventListener("abort", onAbort, { once: true });

        this._activeReject = (err) => {
          if (signal) signal.removeEventListener("abort", onAbort);
          reject(err);
        };

        this._activeHandler = (rawLine) => {
          const line = rawLine.trim();
          if (line.startsWith("info ")) {
            const npsM = /\bnps\s+(\d+)/.exec(line);
            const nodesM = /\bnodes\s+(\d+)/.exec(line);
            if (nodesM) lastNodes = Math.max(lastNodes, Number(nodesM[1]));
            if (npsM && nodesM && Number(nodesM[1]) >= 20_000) {
              const sampleNps = Number(npsM[1]);
              if (sampleNps >= 10_000 && sampleNps <= 5_000_000) {
                this.measuredNps = this.measuredNps
                  ? Math.round(this.measuredNps * 0.7 + sampleNps * 0.3)
                  : sampleNps;
              }
            }
            const parsed = parseUciInfo(line);
            if (parsed) {
              let dMap = byDepth.get(parsed.depth);
              if (!dMap) {
                dMap = new Map();
                byDepth.set(parsed.depth, dMap);
              }
              dMap.set(parsed.multipv, parsed);
              if (
                onProgress &&
                !stopped &&
                parsed.multipv === 1 &&
                parsed.depth >= 8 &&
                parsed.depth > lastProgressDepth
              ) {
                lastProgressDepth = parsed.depth;
                onProgress(collectUniqueLines());
              }
            }
          } else if (line.startsWith("bestmove")) {
            this._activeHandler = null;
            this._activeReject = null;
            if (signal) signal.removeEventListener("abort", onAbort);
            if (stopped || (signal && signal.aborted)) {
              resolve(null);
            } else {
              const elapsedSec = tStart > 0 ? (performance.now() - tStart) / 1000 : 0;
              const actualNodes = lastNodes > 0 ? lastNodes : nodes;
              if (actualNodes >= 15_000 && elapsedSec >= 0.03) {
                const wallNps = Math.round(actualNodes / elapsedSec);
                if (wallNps >= 10_000 && wallNps <= 5_000_000) {
                  if (multipv >= 4 && actualNodes >= 40_000) {
                    this.measuredMainNps = this.measuredMainNps
                      ? Math.round(this.measuredMainNps * 0.65 + wallNps * 0.35)
                      : wallNps;
                  } else if (multipv === 1 && actualNodes >= 15_000) {
                    this.measuredAuxNps = this.measuredAuxNps
                      ? Math.round(this.measuredAuxNps * 0.65 + wallNps * 0.35)
                      : wallNps;
                  }
                  if (!this.measuredNps) this.measuredNps = wallNps;
                }
              }
              resolve(collectUniqueLines());
            }
          }
        };

        tStart = performance.now();
        if (clearHash) w.postMessage("ucinewgame");
        w.postMessage(`setoption name MultiPV value ${multipv}`);
        const posCmd =
          movesUci && movesUci.length > 0
            ? `position fen ${initialFen} moves ${movesUci.join(" ")}`
            : `position fen ${initialFen}`;
        w.postMessage(posCmd);
        w.postMessage(`go nodes ${nodes}`);
      });
    };

    const next = this._tail.then(run, run);
    this._tail = next.catch(() => {});
    return next;
  }
}

function parseUciInfo(line) {
  if (line.includes(" upperbound") || line.includes(" lowerbound")) return null;
  const pvIdx = line.indexOf(" pv ");
  if (pvIdx < 0) return null;
  const pvStr = line.slice(pvIdx + 4).trim();
  const pvMoves = pvStr.split(/\s+/);
  if (!pvMoves.length || pvMoves[0].length < 4) return null;

  const depthM = /\bdepth\s+(\d+)/.exec(line);
  const mpvM = /\bmultipv\s+(\d+)/.exec(line);
  const scoreM = /\bscore\s+(cp|mate)\s+(-?\d+)/.exec(line);
  if (!scoreM) return null;

  return {
    depth: depthM ? Number(depthM[1]) : 0,
    multipv: mpvM ? Number(mpvM[1]) : 1,
    scoreType: scoreM[1],
    scoreVal: Number(scoreM[2]),
    pv: pvMoves,
  };
}

// ---------------------------------------------------------------------------
// Maia-3 5M ONNX Web Worker Client
// ---------------------------------------------------------------------------

class MaiaClient {
  constructor(staticBase, engineBase, onStatus) {
    this.staticBase = staticBase;
    this.engineBase = engineBase;
    this.onStatus = onStatus || (() => {});
    this.worker = null;
    this.nextId = 1;
    this.pending = new Map();
    this.readyPromise = null;
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    const w = new Worker(this.staticBase + "maia_worker.js?v=1");
    w.onmessage = (ev) => {
      const msg = ev.data;
      if (msg.type === "status") {
        this.onStatus(msg);
        return;
      }
      const p = this.pending.get(msg.id);
      if (!p) return;
      this.pending.delete(msg.id);
      if (msg.ok) p.resolve(msg);
      else p.reject(new Error(msg.error || "Maia worker failed"));
    };
    w.onerror = (err) => {
      for (const p of this.pending.values()) p.reject(new Error(err.message || "Maia worker error"));
      this.pending.clear();
    };
    this.worker = w;
    return w;
  }

  _call(payload) {
    const w = this._ensureWorker();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      w.postMessage({ ...payload, id, engineBase: this.engineBase });
    });
  }

  ensureReady() {
    if (!this.readyPromise) {
      this.readyPromise = this._call({ type: "init" }).catch((err) => {
        this.readyPromise = null;
        throw err;
      });
    }
    return this.readyPromise;
  }

  async inferAllLenses(historyFens, isBlack, legalUcis, gameSelfElo, gameOppElo) {
    const selfElos = [gameSelfElo, ...PRESET_ELOS];
    const oppoElos = [gameOppElo, ...PRESET_ELOS];
    const res = await this._call({
      type: "infer_lenses",
      historyFens,
      isBlack,
      legalUcis,
      selfElos,
      oppoElos,
    });
    const out = {};
    for (let i = 0; i < LENSES.length; i++) {
      out[LENSES[i]] = res.probsByLens[i];
    }
    return out;
  }

  async inferBatch(items) {
    const res = await this._call({ type: "infer_batch", items });
    return res.probsList;
  }
}

// ---------------------------------------------------------------------------
// Core Orchestrator: Position Analysis + Progressive Stage 2 Opp MISS + PGN
// ---------------------------------------------------------------------------

function formatPvSan(fen, pvUcis, maxPlies = 8) {
  const c = new Chess(fen);
  const parts = [];
  const limit = Math.min(pvUcis.length, maxPlies);
  for (let i = 0; i < limit; i++) {
    const turn = c.turn();
    const moveNum = Number(c.fen().split(" ")[5]) || 1;
    const played = applyUci(c, pvUcis[i]);
    if (!played) break;
    if (turn === "w") {
      parts.push(`${moveNum}. ${played.san}`);
    } else if (i === 0) {
      parts.push(`${moveNum}... ${played.san}`);
    } else {
      parts.push(played.san);
    }
  }
  return parts.join(" ");
}

function assemblePlyResult({
  chess,
  fen,
  moverKey,
  moverIsWhite,
  moverElo,
  tc,
  legalMoves,
  lines,
  losses,
  evalStrs,
  lensProbs,
  playedUci = null,
}) {
  const nLegal = legalMoves.length;
  const sanByUci = {};
  for (const m of legalMoves) sanByUci[moveToUci(m)] = m.san;

  lines.sort((a, b) => winPctFromScore(b.scoreType, b.scoreVal) - winPctFromScore(a.scoreType, a.scoreVal));
  const top = lines[0];
  const wpBest = winPctFromScore(top.scoreType, top.scoreVal);
  const { evalStr, cpWhite } = formatEvalWhite(top.scoreType, top.scoreVal, moverIsWhite);
  const bestUci = top.pv[0];
  const bestSan = sanByUci[bestUci] || bestUci;

  // Build Lichess-style top engine lines with formatted PV continuation
  const topLines = lines.map((ln) => {
    const u = ln.pv[0];
    const lineWpMover = winPctFromScore(ln.scoreType, ln.scoreVal);
    const { evalStr: lineEvalStr } = formatEvalWhite(ln.scoreType, ln.scoreVal, moverIsWhite);
    return {
      uci: u,
      san: sanByUci[u] || u,
      eval: lineEvalStr,
      loss: Math.round(Math.max(0.0, wpBest - lineWpMover) * 10) / 10,
      pv_san: formatPvSan(fen, ln.pv, 8),
      miss_after_by_lens: null, // Populated progressively by Stage 2
    };
  });

  const sortedLosses = Object.values(losses).sort((a, b) => a - b);
  const tailLoss = nLegal > sortedLosses.length && sortedLosses.length > 0 ? sortedLosses[sortedLosses.length - 1] : 0.0;
  const maxEvalLoss = sortedLosses.length > 0 ? sortedLosses[sortedLosses.length - 1] : 0.0;
  const noMissPossible = nLegal > 1 && sortedLosses.length >= nLegal && maxEvalLoss < BLUNDER_THRESHOLD;

  const lensElos = {
    game: moverElo,
    "600": 600,
    "900": 900,
    "1200": 1200,
    "1500": 1500,
    "1800": 1800,
    "2100": 2100,
    "2400": 2400,
  };

  const lossOf = (mv) => (mv in losses ? losses[mv] : tailLoss);

  const lensesOut = {};
  for (const lkey of LENSES) {
    const rawProbs = lensProbs[lkey];
    if (!rawProbs) continue;

    let rawBm = 0.0;
    let rawEl = 0.0;
    for (const [mv, p] of Object.entries(rawProbs)) {
      const lv = lossOf(mv);
      rawEl += p * lv;
      if (lv >= BLUNDER_THRESHOLD) rawBm += p;
    }

    const calBm = noMissPossible ? 0.0 : calibrateMissProb5M(rawBm, rawEl, lensElos[lkey], wpBest, tc, nLegal);
    const typWpMover = Math.max(0.0, Math.min(100.0, wpBest - rawEl));
    const typWpWhite = moverIsWhite ? typWpMover : 100.0 - typWpMover;

    const sortedAll = Object.entries(rawProbs).sort((a, b) => b[1] - a[1]);
    const topHumanUci = sortedAll.length ? sortedAll[0][0] : bestUci;

    const cands = [];
    const included = new Set();
    const pushCand = (mv, p) => {
      if (!mv || included.has(mv) || !(mv in sanByUci)) return;
      included.add(mv);
      cands.push({
        uci: mv,
        san: sanByUci[mv],
        prob: Math.round(p * 10000) / 10000,
        loss: Math.round(lossOf(mv) * 10) / 10,
        eval: evalStrs[mv] || null,
        is_best: mv === bestUci,
        miss_after: null, // Populated progressively by Stage 2
      });
    };

    for (const [mv, p] of sortedAll) {
      if (cands.length >= 10) break;
      if (mv in evalStrs) pushCand(mv, p);
    }
    for (const ln of lines.slice(0, 5)) {
      const mv = ln.pv[0];
      if (!included.has(mv) && mv in rawProbs) pushCand(mv, rawProbs[mv]);
    }
    if (bestUci in rawProbs) pushCand(bestUci, rawProbs[bestUci]);
    if (playedUci && playedUci in rawProbs) pushCand(playedUci, rawProbs[playedUci]);

    lensesOut[lkey] = {
      low_data: false,
      source: "maia3-5m-live",
      mover_blunder_chance: Math.round(calBm * 10000) / 10000,
      raw_blunder_chance: Math.round(rawBm * 10000) / 10000,
      mover_exp_loss: Math.round(rawEl * 100) / 100,
      typical_wp_mover: Math.round(typWpMover * 10) / 10,
      typical_eval: evalStrFromWpWhite(typWpWhite),
      maia_top_uci: topHumanUci,
      maia_top_san: sanByUci[topHumanUci] || topHumanUci,
      maia_p_best: Math.round((rawProbs[bestUci] || 0) * 10000) / 10000,
      candidates: cands,
    };
  }

  return {
    fen,
    mover: moverKey,
    mover_elo: moverElo,
    tc,
    wp_mover: Math.round(wpBest * 100) / 100,
    wp_white: Math.round((moverIsWhite ? wpBest : 100.0 - wpBest) * 100) / 100,
    eval_str: evalStr,
    cp_white: cpWhite,
    best_uci: bestUci,
    best_san: bestSan,
    n_legal: nLegal,
    draw_reason: null,
    no_miss_possible: noMissPossible,
    top_lines: topLines,
    lenses: lensesOut,
    _live: true,
    _missAfterCount: 0,
  };
}

class LiveTwoBarsEngine {
  constructor() {
    this.staticBase = resolveStaticBase();
    this.engineBase = this.staticBase + "engine/";
    this.searchPresets = SEARCH_PRESETS;
    this._statusListeners = new Set();
    this.status = { sfReady: false, maiaReady: false, message: "Idle" };

    this.sf = new StockfishClient(this.engineBase, (st) => this._handleStatus(st));
    this.maia = new MaiaClient(this.staticBase, this.engineBase, (st) => this._handleStatus(st));

    this._posCache = new Map(); // cacheKey -> full assembled position result
    this._maxCache = 250;
    this._calPromise = null;
    this._calAbortCtrl = null;
  }

  onStatus(fn) {
    this._statusListeners.add(fn);
    return () => this._statusListeners.delete(fn);
  }

  _handleStatus(st) {
    if (st.status === "sf_ready") this.status.sfReady = true;
    if (st.status === "ready") this.status.maiaReady = true;
    this.status.message = st.message || "";
    for (const fn of this._statusListeners) fn({ ...this.status, raw: st });
  }

  getMeasuredNps() {
    return (this.sf && (this.sf.measuredMainNps || this.sf.measuredNps)) || null;
  }

  getSpeedCalibration() {
    if (!this.sf) return null;
    const baseMain = this.sf.measuredMainNps || this.sf.measuredNps;
    if (!baseMain) return null;
    const npsAux = this.sf.measuredAuxNps || Math.round(baseMain * 1.15);
    return { npsMain: baseMain, npsAux };
  }

  cancelCalibration() {
    if (this._calAbortCtrl) {
      this._calAbortCtrl.abort();
      this._calAbortCtrl = null;
    }
  }

  /**
   * Silently run a brief Stockfish micro-benchmark (~250–450ms) on a representative middlegame
   * position so full-game ETA estimates calibrate to this device's CPU/WASM speed.
   * Abortable via cancelCalibration() so it never blocks interactive live searches.
   */
  async calibrateSpeed({ timeoutMs = 4000 } = {}) {
    if (this.sf && this.sf.measuredMainNps && this.sf.measuredAuxNps) {
      return this.getSpeedCalibration();
    }
    if (!this._calPromise) {
      const ctrl = new AbortController();
      this._calAbortCtrl = ctrl;
      const benchFen = "r1bq1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 4 8";

      // Warm Maia-3 in parallel without blocking Stockfish speed measurement
      this.maia.ensureReady().catch(() => {});

      this._calPromise = (async () => {
        try {
          if (!this.sf.measuredMainNps) {
            await this.sf.search({
              initialFen: benchFen,
              movesUci: [],
              nodes: 60_000,
              multipv: MULTIPV_MAIN,
              clearHash: true,
              signal: ctrl.signal,
            });
          }
          if (ctrl.signal.aborted) return this.getSpeedCalibration();
          if (!this.sf.measuredAuxNps) {
            await this.sf.search({
              initialFen: benchFen,
              movesUci: [],
              nodes: 20_000,
              multipv: 1,
              clearHash: true,
              signal: ctrl.signal,
            });
          }
        } catch (_e) {
          // Non-fatal; caller falls back to baseline estimates
        } finally {
          if (this._calAbortCtrl === ctrl) this._calAbortCtrl = null;
          this._calPromise = null;
        }
        return this.getSpeedCalibration();
      })();
    }

    if (timeoutMs > 0) {
      return Promise.race([
        this._calPromise,
        new Promise((resolve) => setTimeout(() => resolve(this.getSpeedCalibration()), timeoutMs)),
      ]);
    }
    return this._calPromise;
  }

  async warmUp() {
    await Promise.all([this.sf.ensureReady(), this.maia.ensureReady()]);
  }

  _cacheKey(historyFens, whiteElo, blackElo, tc, nodesMain) {
    return `${historyFens.join("|")}#${whiteElo}/${blackElo}/${tc}@${nodesMain}`;
  }

  _cacheGet(key) {
    const v = this._posCache.get(key);
    if (v !== undefined) {
      this._posCache.delete(key);
      this._posCache.set(key, v);
    }
    return v;
  }

  _cacheSet(key, val) {
    this._posCache.set(key, val);
    while (this._posCache.size > this._maxCache) {
      const firstKey = this._posCache.keys().next().value;
      this._posCache.delete(firstKey);
    }
  }

  /**
   * Check whether a position reached from `initialFen` + `movesBefore` is an automatic or
   * claimable terminal draw/mate under our OTB-aware Tier 1/2 rules.
   */
  getTerminalDrawReason(initialFen, movesBefore = [], hasNextPlayedMove = false) {
    try {
      const { chess, allFens } = buildBoardAndHistory(initialFen, movesBefore);
      const st = getDrawStatus(chess, allFens, hasNextPlayedMove);
      return st ? st.reason : null;
    } catch {
      return null;
    }
  }

  /**
   * Evaluate a single position (all 8 lenses) in parallel across Stockfish 19 Lite + Maia-3 5M.
   */
  async analyzePosition({
    initialFen,
    movesBefore,
    whiteElo = 1600,
    blackElo = 1600,
    tc = "rapid",
    playedUci = null,
    nodesMain = NODES_MAIN,
    nodesAux = NODES_AUX,
    multipvMax = MULTIPV_MAIN,
    onPreview = null,
    signal = null,
  }) {
    const { chess, historyFens, allFens } = buildBoardAndHistory(initialFen, movesBefore);
    const fen = chess.fen();
    const legalMoves = chess.moves({ verbose: true });
    const moverKey = chess.turn();
    const moverIsWhite = moverKey === "w";
    const moverElo = moverIsWhite ? whiteElo : blackElo;
    const oppElo = moverIsWhite ? blackElo : whiteElo;

    // Tier 1 (automatic in all rulesets) & Tier 2 (50-move / end-of-game 3-fold) short-circuit
    const drawStatus = getDrawStatus(chess, allFens, Boolean(playedUci));
    if (drawStatus || legalMoves.length === 0) {
      const isMate = drawStatus ? drawStatus.isMate : chess.isCheckmate();
      const drawReason = drawStatus ? drawStatus.reason : (isMate ? "checkmate" : "stalemate");
      const wpMover = isMate ? 0.0 : 50.0;
      const wpWhite = moverIsWhite ? wpMover : 100.0 - wpMover;
      const evalStr = isMate ? "#" : "0.00";
      const emptyLenses = {};
      for (const lk of LENSES) {
        emptyLenses[lk] = {
          low_data: false,
          source: "terminal",
          mover_blunder_chance: 0.0,
          raw_blunder_chance: 0.0,
          mover_exp_loss: 0.0,
          typical_wp_mover: wpMover,
          typical_eval: evalStr,
          candidates: [],
        };
      }
      return {
        fen,
        mover: moverKey,
        mover_elo: moverElo,
        tc,
        wp_mover: wpMover,
        wp_white: wpWhite,
        eval_str: evalStr,
        cp_white: isMate ? (moverIsWhite ? -10000 : 10000) : 0,
        best_uci: null,
        best_san: null,
        n_legal: legalMoves.length,
        draw_reason: drawReason,
        no_miss_possible: false,
        top_lines: [],
        lenses: emptyLenses,
        _live: true,
        _missAfterCount: 99,
      };
    }

    const key = this._cacheKey(historyFens, whiteElo, blackElo, tc, nodesMain);
    const cached = this._cacheGet(key);
    if (cached) return cached;

    const legalUcis = legalMoves.map(moveToUci);
    const mpv = Math.min(multipvMax, Math.max(1, legalUcis.length));

    // Fire Maia-3 (all 8 lenses) and Stockfish MultiPV in parallel across both Web Workers!
    let resolvedLensProbs = null;
    const maiaPromise = this.maia
      .inferAllLenses(historyFens, !moverIsWhite, legalUcis, moverElo, oppElo)
      .then((res) => {
        resolvedLensProbs = res;
        return res;
      });

    const lensElos = {
      game: moverElo,
      "600": 600,
      "900": 900,
      "1200": 1200,
      "1500": 1500,
      "1800": 1800,
      "2100": 2100,
      "2400": 2400,
    };

    const sfPromise = this.sf.search({
      initialFen,
      movesUci: movesBefore,
      nodes: nodesMain,
      multipv: mpv,
      clearHash: true,
      signal,
      onProgress: onPreview
        ? (partialLines) => {
            if (!partialLines.length) return;
            const sortedPartial = partialLines
              .slice()
              .sort((a, b) => winPctFromScore(b.scoreType, b.scoreVal) - winPctFromScore(a.scoreType, a.scoreVal));
            const top = sortedPartial[0];
            const wpMover = winPctFromScore(top.scoreType, top.scoreVal);
            const { evalStr } = formatEvalWhite(top.scoreType, top.scoreVal, moverIsWhite);

            // Stream live MISS estimate on the MISS bar alongside EVAL once Maia-3 (~12ms) finishes
            let missByLens = null;
            if (resolvedLensProbs) {
              const pLosses = {};
              for (const ln of sortedPartial) {
                pLosses[ln.pv[0]] = Math.max(0.0, wpMover - winPctFromScore(ln.scoreType, ln.scoreVal));
              }
              const pVals = Object.values(pLosses).sort((a, b) => a - b);
              const pTail = legalUcis.length > pVals.length && pVals.length > 0 ? pVals[pVals.length - 1] : 0.0;
              const pAllSafe =
                legalUcis.length > 1 && pVals.length >= legalUcis.length && pVals[pVals.length - 1] < BLUNDER_THRESHOLD;
              missByLens = {};
              for (const lk of LENSES) {
                const rp = resolvedLensProbs[lk];
                if (!rp) continue;
                let rBm = 0.0;
                let rEl = 0.0;
                for (const [mv, p] of Object.entries(rp)) {
                  const lv = mv in pLosses ? pLosses[mv] : pTail;
                  rEl += p * lv;
                  if (lv >= BLUNDER_THRESHOLD) rBm += p;
                }
                missByLens[lk] =
                  wpMover < BLUNDER_THRESHOLD || legalUcis.length <= 1 || pAllSafe
                    ? null
                    : calibrateMissProb5M(rBm, rEl, lensElos[lk], wpMover, tc, legalUcis.length);
              }
            }

            onPreview({
              depth: top.depth,
              wp_mover: Math.round(wpMover * 100) / 100,
              wp_white: Math.round((moverIsWhite ? wpMover : 100.0 - wpMover) * 100) / 100,
              eval_str: evalStr,
              miss_by_lens: missByLens,
            });
          }
        : null,
    });

    const [lensProbs, lines] = await Promise.all([maiaPromise, sfPromise]);
    if (!lines || !lines.length || (signal && signal.aborted)) return null;

    lines.sort((a, b) => winPctFromScore(b.scoreType, b.scoreVal) - winPctFromScore(a.scoreType, a.scoreVal));
    const wpBest = winPctFromScore(lines[0].scoreType, lines[0].scoreVal);

    const losses = {};
    const evalStrs = {};
    for (const ln of lines) {
      const u = ln.pv[0];
      losses[u] = Math.max(0.0, wpBest - winPctFromScore(ln.scoreType, ln.scoreVal));
      evalStrs[u] = formatEvalWhite(ln.scoreType, ln.scoreVal, moverIsWhite).evalStr;
    }

    // Collect top human moves outside MultiPV across all 8 lenses
    const needSet = new Set();
    for (const lkey of LENSES) {
      const lp = lensProbs[lkey];
      if (!lp) continue;
      let cum = 0.0;
      const entries = Object.entries(lp).sort((a, b) => b[1] - a[1]);
      for (const [mv, p] of entries) {
        if (cum >= MAIA_MASS || p < MAIA_MIN_P) break;
        cum += p;
        if (!(mv in losses)) needSet.add(mv);
      }
    }
    if (playedUci && !(playedUci in losses) && legalUcis.includes(playedUci)) {
      needSet.add(playedUci);
    }

    const histKeyCounts = new Map();
    for (const f of allFens) {
      const k = fenPositionKey(f);
      histKeyCounts.set(k, (histKeyCounts.get(k) || 0) + 1);
    }

    // Evaluate remaining needed human candidate moves deterministically
    for (const mv of Array.from(needSet).sort()) {
      if (signal && signal.aborted) return null;
      const childChess = new Chess(fen);
      applyUci(childChess, mv);
      if (childChess.isCheckmate()) {
        losses[mv] = Math.max(0.0, wpBest - 100.0);
        evalStrs[mv] = "#";
        continue;
      }
      const childKey = fenPositionKey(childChess.fen());
      if (childChess.isDraw() || (histKeyCounts.get(childKey) || 0) >= 2) {
        losses[mv] = Math.max(0.0, wpBest - 50.0);
        evalStrs[mv] = "0.00";
        continue;
      }
      const auxLines = await this.sf.search({
        initialFen,
        movesUci: [...movesBefore, mv],
        nodes: nodesAux,
        multipv: 1,
        clearHash: true,
        signal,
      });
      if (!auxLines || !auxLines.length || (signal && signal.aborted)) return null;
      // Note: auxLines[0] score is from OPPONENT's POV (side to move after mv)
      const oppScore = auxLines[0];
      const oppWp = winPctFromScore(oppScore.scoreType, oppScore.scoreVal);
      const moverWpAfter = 100.0 - oppWp;
      losses[mv] = Math.max(0.0, wpBest - moverWpAfter);
      evalStrs[mv] = formatEvalWhite(oppScore.scoreType, oppScore.scoreVal, !moverIsWhite).evalStr;
    }

    const result = assemblePlyResult({
      chess,
      fen,
      moverKey,
      moverIsWhite,
      moverElo,
      tc,
      legalMoves,
      lines,
      losses,
      evalStrs,
      lensProbs,
      playedUci,
    });
    this._cacheSet(key, result);
    return result;
  }

  /**
   * Fast MultiPV fetch to populate PV continuations (`top_lines`) on precomputed showcase positions
   * without overwriting their precomputed 300k EVAL / Maia-3 23M MISS values.
   */
  async fetchTopLines({ initialFen, movesBefore, multipv = 5, nodes = 80_000, signal = null }) {
    const { chess, allFens } = buildBoardAndHistory(initialFen, movesBefore);
    const fen = chess.fen();
    const legalMoves = chess.moves({ verbose: true });
    if (!legalMoves.length || getDrawStatus(chess, allFens, false)) return [];
    const moverIsWhite = chess.turn() === "w";
    const sanByUci = {};
    for (const m of legalMoves) sanByUci[moveToUci(m)] = m.san;

    const mpv = Math.min(multipv, legalMoves.length);
    const lines = await this.sf.search({
      initialFen,
      movesUci: movesBefore,
      nodes,
      multipv: mpv,
      clearHash: true,
      signal,
    });
    if (!lines || !lines.length || (signal && signal.aborted)) return null;

    lines.sort((a, b) => winPctFromScore(b.scoreType, b.scoreVal) - winPctFromScore(a.scoreType, a.scoreVal));
    const wpBest = winPctFromScore(lines[0].scoreType, lines[0].scoreVal);
    return lines.map((ln) => {
      const u = ln.pv[0];
      const lineWp = winPctFromScore(ln.scoreType, ln.scoreVal);
      return {
        uci: u,
        san: sanByUci[u] || u,
        eval: formatEvalWhite(ln.scoreType, ln.scoreVal, moverIsWhite).evalStr,
        loss: Math.round(Math.max(0.0, wpBest - lineWp) * 10) / 10,
        pv_san: formatPvSan(fen, ln.pv, 8),
        miss_after_by_lens: null,
      };
    });
  }

  /**
   * Stage 2 Progressive Stream: Computes MISS AFTER (opponent's MISS after each candidate move)
   * for both the top engine lines above the move list AND the top viable candidates in Deep-Dive.
   */
  async streamMissAfter({
    initialFen,
    movesBefore,
    whiteElo = 1600,
    blackElo = 1600,
    tc = "rapid",
    parentResult,
    activeLens = "game",
    maxLines = MAX_OPP_MISS_CANDIDATES,
    includeDeepDiveCands = false,
    nodesChildMain = NODES_CHILD_MAIN,
    nodesChildAux = NODES_CHILD_AUX,
    signal = null,
    onCandidate = null,
  }) {
    if (!parentResult || !parentResult.lenses || parentResult.draw_reason || maxLines <= 0) return;

    if (!parentResult._missAfterDoneUcis) parentResult._missAfterDoneUcis = new Set();
    if (!parentResult._deepMissAfterLenses) parentResult._deepMissAfterLenses = new Set();
    const doneUcis = parentResult._missAfterDoneUcis;

    // 1. Collect ordered unique target UCIs: first the visible top engine lines (1..maxLines),
    //    then (if Deep-Dive is open) ALL remaining candidate moves in the active lens (best eval first)
    //    so every row in the Candidate Moves table receives its MISS AFTER percentage.
    const orderedUcis = [];
    const seen = new Set();
    const pushUci = (u) => {
      if (!u || seen.has(u)) return;
      seen.add(u);
      orderedUcis.push(u);
    };

    const topLines = Array.isArray(parentResult.top_lines) ? parentResult.top_lines : [];
    for (const ln of topLines.slice(0, maxLines)) {
      pushUci(ln.uci);
    }

    if (includeDeepDiveCands) {
      const activeData = parentResult.lenses[activeLens] || parentResult.lenses.game;
      const cands = activeData && activeData.candidates ? activeData.candidates : [];
      const sortedCands = cands
        .slice()
        .sort((a, b) => (a.loss !== b.loss ? a.loss - b.loss : b.prob - a.prob));
      for (const c of sortedCands) {
        pushUci(c.uci);
      }
    }

    for (const uci of orderedUcis) {
      if (signal && signal.aborted) return;

      // Skip if this child UCI was already evaluated (including terminal/lost-floor null results)
      if (doneUcis.has(uci)) continue;
      const existingLine = topLines.find((x) => x.uci === uci && x.miss_after_by_lens);
      if (existingLine) {
        for (const lk of LENSES) {
          const pLens = parentResult.lenses[lk];
          if (pLens && pLens.candidates) {
            const hit = pLens.candidates.find((x) => x.uci === uci);
            if (hit) hit.miss_after = existingLine.miss_after_by_lens[lk];
          }
        }
        doneUcis.add(uci);
        continue;
      }

      const childMoves = [...movesBefore, uci];
      const childRes = await this.analyzePosition({
        initialFen,
        movesBefore: childMoves,
        whiteElo,
        blackElo,
        tc,
        nodesMain: nodesChildMain,
        nodesAux: nodesChildAux,
        multipvMax: MULTIPV_CHILD,
        signal,
      });
      if (!childRes || (signal && signal.aborted)) return;

      const missAfterByLens = {};
      for (const lk of LENSES) {
        const cl = childRes.lenses[lk];
        const oppNoMiss =
          childRes.wp_mover < BLUNDER_THRESHOLD ||
          childRes.n_legal <= 1 ||
          Boolean(childRes.draw_reason) ||
          Boolean(childRes.no_miss_possible);
        const val = !cl || oppNoMiss ? null : cl.mover_blunder_chance;
        missAfterByLens[lk] = val;
        const pLens = parentResult.lenses[lk];
        if (pLens && pLens.candidates) {
          const hit = pLens.candidates.find((x) => x.uci === uci);
          if (hit) hit.miss_after = val;
        }
      }
      const lineHit = topLines.find((x) => x.uci === uci);
      if (lineHit) {
        lineHit.miss_after_by_lens = missAfterByLens;
      }
      doneUcis.add(uci);
      if (onCandidate) {
        onCandidate({
          uci,
          missAfterByLens,
          childEvalStr: childRes.eval_str,
          childWpMover: childRes.wp_mover,
        });
      }
    }
    parentResult._missAfterCount = Math.max(parentResult._missAfterCount || 0, maxLines);
    if (includeDeepDiveCands) {
      parentResult._deepMissAfterLenses.add(activeLens);
    }
  }

  // -------------------------------------------------------------------------
  // Client-Side PGN & FEN Loader (Instant — Zero Wait!)
  // -------------------------------------------------------------------------

  /**
   * Classify a single unified import input into:
   *   - "empty"
   *   - "fen"
   *   - "pgn"
   *   - "unknown" (with user-facing `error`)
   */
  classifyImportInput(raw) {
    const text = (raw || "").trim();
    if (!text) return { kind: "empty", value: "" };

    const isSingleLine = !/[\r\n]/.test(text);

    // 1. FEN position
    if (this.looksLikeFen(text)) {
      return { kind: "fen", value: text };
    }

    // 2. Reject single-line URLs cleanly before checking PGN heuristics
    if (isSingleLine && (/^(?:https?:\/\/|www\.)/i.test(text) || /^[a-z0-9-]+(?:\.[a-z0-9-]+)+\/\S*$/i.test(text))) {
      return {
        kind: "unknown",
        value: text,
        error: "Couldn't recognize that input. Paste a PGN or FEN position.",
      };
    }

    // 3. PGN: tag headers, numbered move text, or bare SAN moves from starting position
    if (/^\s*\[[A-Za-z0-9_]+\s+"[^"]*"\]/m.test(text)) {
      return { kind: "pgn", value: text };
    }
    if (/(?:^|\s)\d+\.(?:\.\.)?\s*(?:O-O(?:-O)?|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?)(?=\s|$|[!?.,;})])/.test(text)) {
      return { kind: "pgn", value: text };
    }

    const { moves } = parsePgnMainline(text);
    if (moves.length > 0) {
      const sanRe = /^(?:O-O(?:-O)?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h](?:x[a-h])?[1-8](?:=[QRBN])?)[+#]?$/;
      const sample = moves.slice(0, 4);
      if (sample.every((m) => sanRe.test(m.san))) {
        try {
          const probe = new Chess();
          if (probe.move(sample[0].san, { strict: false })) {
            return { kind: "pgn", value: text };
          }
        } catch (_e) {
          // fall through to unknown
        }
      }
    }

    return {
      kind: "unknown",
      value: text,
      error: "Couldn't recognize that input. Paste a PGN or FEN position.",
    };
  }

  /**
   * Parse any PGN string (raw or annotated — Lichess, Chess.com, studies, etc.)
   * instantaneously (<15 ms) into our live game skeleton.
   * Each ply holds fen/fen_after/san/uci/clock and gets evaluated live on demand!
   */
  parsePgnToLiveGame(pgnText) {
    const cleanPgn = (pgnText || "").trim();
    if (!cleanPgn) throw new Error("Provide a PGN string.");

    const { headers, moves, resultMarker } = parsePgnMainline(cleanPgn);

    const rawW = parseInt(headers.WhiteElo, 10);
    const rawB = parseInt(headers.BlackElo, 10);
    const hasGameElo = !Number.isNaN(rawW) || !Number.isNaN(rawB);
    const clampElo = (n) => (Number.isNaN(n) ? 1500 : Math.max(600, Math.min(3000, n)));

    const whiteElo = clampElo(rawW);
    const blackElo = clampElo(rawB);
    const tcRaw = headers.TimeControl || "600+0";
    const tc = tcCategory(tcRaw);

    const fenKey = Object.keys(headers).find((k) => k.toLowerCase() === "fen");
    const rawFen = fenKey ? (headers[fenKey] || "").trim() : "";
    let initialFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    if (rawFen) {
      const cleanedFen = rawFen.replace(/\s+/g, " ");
      const fenParts = cleanedFen.split(" ");
      if (fenParts.length === 4) initialFen = `${cleanedFen} 0 1`;
      else if (fenParts.length === 5) initialFen = `${cleanedFen} 1`;
      else initialFen = cleanedFen;
    }

    if (!moves.length) {
      if (rawFen) {
        return this.parseFenToLiveGame(rawFen);
      }
      throw new Error("Game contains no moves.");
    }

    let replay;
    try {
      replay = new Chess(initialFen);
    } catch (e) {
      throw new Error(`Could not parse PGN FEN header: ${e.message || e}`);
    }
    initialFen = replay.fen();

    const plies = [];
    for (let i = 0; i < moves.length; i++) {
      const item = moves[i];
      const fenBefore = replay.fen();
      const mover = replay.turn();
      const moveNum = Number(fenBefore.split(" ")[5]) || Math.floor(i / 2) + 1;
      let played = null;
      try {
        played = replay.move(item.san, { strict: false });
      } catch (_e) {
        played = null;
      }
      if (!played) {
        throw new Error(`Could not parse PGN: invalid move "${item.san}" at move ${moveNum}.`);
      }
      const fenAfter = replay.fen();
      const uci = moveToUci(played);

      plies.push({
        ply: i,
        move_num: moveNum,
        mover,
        mover_elo: mover === "w" ? whiteElo : blackElo,
        tc,
        fen: fenBefore,
        fen_after: fenAfter,
        uci,
        san: played.san,
        clock: item.clockSec,
        // Live fields populated lazily by analyzePosition:
        wp_mover: null,
        wp_white: null,
        eval_str: null,
        cp_white: null,
        best_uci: null,
        best_san: null,
        n_legal: null,
        played_loss: null,
        played_eval_str: null,
        lenses: null,
      });
    }

    const headerResult = headers.Result && headers.Result !== "*" ? headers.Result : null;
    const result = headerResult || resultMarker || headers.Result || "*";

    return {
      type: "live_game",
      is_live: true,
      meta: {
        event: headers.Event || "",
        site: headers.Site || "",
        date: headers.Date || "",
        white: headers.White && headers.White !== "?" ? headers.White : "White",
        black: headers.Black && headers.Black !== "?" ? headers.Black : "Black",
        white_elo: whiteElo,
        black_elo: blackElo,
        has_game_elo: hasGameElo,
        result,
        time_control: tcRaw,
        tc,
        opening: headers.Opening || "",
        initial_fen: initialFen,
      },
      plies,
      summary: null,
      pgn: cleanPgn,
    };
  }

  /**
   * Heuristic check for whether raw text looks like a single-line FEN string.
   */
  looksLikeFen(raw) {
    const s = (raw || "").trim();
    if (!s || s.includes("\n") || s.startsWith("[")) return false;
    const parts = s.split(/\s+/);
    if (parts.length < 2 || parts.length > 6) return false;
    return parts[0].split("/").length === 8 && /^[wb]$/i.test(parts[1]);
  }

  /**
   * Validate a FEN string (accepting 4-, 5-, or 6-field FENs) and return a live interactive position.
   */
  parseFenToLiveGame(rawFen) {
    const cleaned = (rawFen || "").trim().replace(/\s+/g, " ");
    if (!cleaned) throw new Error("Enter a valid FEN position.");
    const parts = cleaned.split(" ");
    let normalized = cleaned;
    if (parts.length === 4) normalized = `${cleaned} 0 1`;
    else if (parts.length === 5) normalized = `${cleaned} 1`;

    let chess;
    try {
      chess = new Chess(normalized);
    } catch (e) {
      throw new Error(`Invalid FEN position: ${e.message || "check board syntax"}`);
    }
    const g = this.createScratchGame(1500, 1500, "rapid", chess.fen());
    g.meta.event = "Custom FEN Position";
    return g;
  }

  /**
   * Create a fresh empty interactive board (for exploring moves directly from the landing page!).
   */
  createScratchGame(whiteElo = 1500, blackElo = 1500, tc = "rapid", initialFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") {
    return {
      type: "live_game",
      is_live: true,
      is_scratch: true,
      meta: {
        event: "Interactive Board",
        white: "White",
        black: "Black",
        white_elo: whiteElo,
        black_elo: blackElo,
        has_game_elo: false,
        result: "*",
        time_control: "600+0",
        tc,
        opening: "",
        initial_fen: initialFen,
      },
      plies: [],
      summary: null,
    };
  }

  /**
   * Validate & apply an interactive user move (click-to-move / drag-and-drop) on `fen`.
   */
  getLegalDestinations(fen) {
    const c = new Chess(fen);
    const map = {};
    for (const m of c.moves({ verbose: true })) {
      if (!map[m.from]) map[m.from] = [];
      map[m.from].push({ to: m.to, promotion: m.promotion || null, san: m.san, uci: moveToUci(m) });
    }
    return map;
  }

  tryMove(fen, fromSq, toSq, promotion = "q") {
    const c = new Chess(fen);
    const legal = c.moves({ verbose: true }).filter((m) => m.from === fromSq && m.to === toSq);
    if (!legal.length) return null;
    const chosen = legal.length > 1 ? (legal.find((m) => m.promotion === promotion) || legal[0]) : legal[0];
    const played = c.move(chosen);
    return {
      from: played.from,
      to: played.to,
      promotion: played.promotion || null,
      uci: moveToUci(played),
      san: played.san,
      fenBefore: fen,
      fenAfter: c.fen(),
      mover: played.color,
      moveNum: Number(fen.split(" ")[5]) || 1,
    };
  }
}

window.TwoBarsLiveEngine = new LiveTwoBarsEngine();
window.TwoBarsChess = Chess;
export default window.TwoBarsLiveEngine;
