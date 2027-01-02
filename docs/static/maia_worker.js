/* Web Worker: Maia-3 5M (FP16-weights ONNX) via onnxruntime-web (single-threaded SIMD WASM).
 * Mirrors `maia3/dataset.py` + `maia3/utils.py` tokenization & move indexing bit-for-bit.
 */
"use strict";

let ortSession = null;
let initPromise = null;

const PIECE_IDX = {
  P: 0, N: 1, B: 2, R: 3, Q: 4, K: 5,
  p: 6, n: 7, b: 8, r: 9, q: 10, k: 11,
};

const MIRROR_PIECE_IDX = {
  p: 0, n: 1, b: 2, r: 3, q: 4, k: 5,
  P: 6, N: 7, B: 8, R: 9, Q: 10, K: 11,
};

const PROMO_IDX = { q: 0, r: 1, b: 2, n: 3 };

/**
 * Tokenize a single FEN into Float32Array(64 * 12) matching `maia3.dataset.tokenize_board`.
 * Squares are indexed 0..63 = rank*8 + file (rank 0 = '1', file 0 = 'a').
 * If Black to move, mirrors vertically (rank -> 7 - rank) and swaps piece colors.
 */
function tokenizeFen(fen) {
  const parts = fen.split(" ");
  const boardStr = parts[0];
  const isBlack = parts[1] === "b";
  const out = new Float32Array(64 * 12);
  const pmap = isBlack ? MIRROR_PIECE_IDX : PIECE_IDX;

  let rank = 7;
  let file = 0;
  for (let i = 0; i < boardStr.length; i++) {
    const ch = boardStr[i];
    if (ch === "/") {
      rank -= 1;
      file = 0;
    } else if (ch >= "1" && ch <= "8") {
      file += ch.charCodeAt(0) - 48;
    } else {
      const chIdx = pmap[ch];
      if (chIdx !== undefined) {
        const mappedRank = isBlack ? 7 - rank : rank;
        const sq = mappedRank * 8 + file;
        out[sq * 12 + chIdx] = 1.0;
      }
      file += 1;
    }
  }
  return out;
}

/**
 * Pack up to 8 historical FENs (oldest -> newest, current position last) into
 * Float32Array(64 * 96), left-padding with the earliest FEN when < 8 plies.
 */
function buildHistoryTensorData(historyFens) {
  const n = historyFens.length;
  const frames = new Array(n);
  for (let i = 0; i < n; i++) frames[i] = tokenizeFen(historyFens[i]);

  const padCount = Math.max(0, 8 - n);
  const out = new Float32Array(64 * 96);
  for (let sq = 0; sq < 64; sq++) {
    const sqBase = sq * 96;
    const fBase = sq * 12;
    for (let slot = 0; slot < 8; slot++) {
      const frame = slot < padCount ? frames[0] : frames[slot - padCount];
      const dst = sqBase + slot * 12;
      for (let c = 0; c < 12; c++) {
        out[dst + c] = frame[fBase + c];
      }
    }
  }
  return out;
}

/**
 * Map a UCI move to its exact index in `maia3.utils.get_all_possible_moves()` (0..4351).
 */
function uciToMaiaIndex(uci, isBlack) {
  const f1 = uci.charCodeAt(0) - 97;
  let r1 = uci.charCodeAt(1) - 49;
  const f2 = uci.charCodeAt(2) - 97;
  let r2 = uci.charCodeAt(3) - 49;
  if (isBlack) {
    r1 = 7 - r1;
    r2 = 7 - r2;
  }
  if (uci.length === 5) {
    const p = PROMO_IDX[uci[4]];
    if (p === undefined) return -1;
    return 4096 + (f1 * 8 + f2) * 4 + p;
  }
  return (r1 * 8 + f1) * 64 + (r2 * 8 + f2);
}

/**
 * Masked softmax over legal moves for row `rowOffset` in flat logits Float32Array.
 */
function maskedLegalSoftmax(logits, rowOffset, legalUcis, isBlack) {
  const indices = new Int32Array(legalUcis.length);
  let maxVal = -Infinity;
  for (let i = 0; i < legalUcis.length; i++) {
    const idx = uciToMaiaIndex(legalUcis[i], isBlack);
    indices[i] = idx;
    if (idx >= 0) {
      const v = logits[rowOffset + idx];
      if (v > maxVal) maxVal = v;
    }
  }
  const exps = new Float64Array(legalUcis.length);
  let sum = 0.0;
  for (let i = 0; i < legalUcis.length; i++) {
    const idx = indices[i];
    if (idx >= 0) {
      const e = Math.exp(logits[rowOffset + idx] - maxVal);
      exps[i] = e;
      sum += e;
    }
  }
  const probs = {};
  const denom = sum || 1.0;
  for (let i = 0; i < legalUcis.length; i++) {
    if (indices[i] >= 0) {
      probs[legalUcis[i]] = exps[i] / denom;
    }
  }
  return probs;
}

async function ensureInitialized(engineBase) {
  if (ortSession) return ortSession;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    self.postMessage({ type: "status", status: "loading_maia", message: "Loading Maia-3 5M (10 MB)..." });
    importScripts(engineBase + "ort.wasm.min.js");
    self.ort.env.wasm.numThreads = 1;
    self.ort.env.wasm.simd = true;
    self.ort.env.wasm.wasmPaths = engineBase;

    const modelUrl = engineBase + "maia3-5m-fp16w.onnx";
    const resp = await fetch(modelUrl);
    if (!resp.ok) throw new Error(`Failed to fetch Maia-3 ONNX (${resp.status})`);
    const buf = await resp.arrayBuffer();

    ortSession = await self.ort.InferenceSession.create(buf, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    self.postMessage({ type: "status", status: "ready", message: "Maia-3 ready" });
    return ortSession;
  })();

  try {
    return await initPromise;
  } catch (err) {
    initPromise = null;
    throw err;
  }
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") {
      await ensureInitialized(msg.engineBase);
      self.postMessage({ id: msg.id, ok: true });
      return;
    }

    const sess = await ensureInitialized(msg.engineBase);

    if (msg.type === "infer_lenses") {
      const B = msg.selfElos.length;
      const single = buildHistoryTensorData(msg.historyFens);
      const batchTok = new Float32Array(B * 64 * 96);
      for (let b = 0; b < B; b++) {
        batchTok.set(single, b * 64 * 96);
      }
      const feeds = {
        tokens: new self.ort.Tensor("float32", batchTok, [B, 64, 96]),
        self_elos: new self.ort.Tensor("float32", Float32Array.from(msg.selfElos), [B]),
        oppo_elos: new self.ort.Tensor("float32", Float32Array.from(msg.oppoElos), [B]),
      };
      const results = await sess.run(feeds);
      const logits = results.logits_move.data;
      const probsByLens = new Array(B);
      for (let b = 0; b < B; b++) {
        probsByLens[b] = maskedLegalSoftmax(logits, b * 4352, msg.legalUcis, msg.isBlack);
      }
      self.postMessage({ id: msg.id, ok: true, probsByLens });
      return;
    }

    if (msg.type === "infer_batch") {
      const items = msg.items || [];
      const B = items.length;
      if (B === 0) {
        self.postMessage({ id: msg.id, ok: true, probsList: [] });
        return;
      }
      const batchTok = new Float32Array(B * 64 * 96);
      const se = new Float32Array(B);
      const oe = new Float32Array(B);
      for (let b = 0; b < B; b++) {
        batchTok.set(buildHistoryTensorData(items[b].historyFens), b * 64 * 96);
        se[b] = items[b].selfElo;
        oe[b] = items[b].oppoElo;
      }
      const feeds = {
        tokens: new self.ort.Tensor("float32", batchTok, [B, 64, 96]),
        self_elos: new self.ort.Tensor("float32", se, [B]),
        oppo_elos: new self.ort.Tensor("float32", oe, [B]),
      };
      const results = await sess.run(feeds);
      const logits = results.logits_move.data;
      const probsList = new Array(B);
      for (let b = 0; b < B; b++) {
        probsList[b] = maskedLegalSoftmax(logits, b * 4352, items[b].legalUcis, items[b].isBlack);
      }
      self.postMessage({ id: msg.id, ok: true, probsList });
      return;
    }

    throw new Error(`Unknown maia_worker message type: ${msg.type}`);
  } catch (err) {
    self.postMessage({ id: msg.id, ok: false, error: err && err.message ? err.message : String(err) });
  }
};
