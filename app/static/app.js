/* TwoBars — Live In-Browser EVAL + MISS Chess Analysis */
(function () {
  const IS_STATIC = Boolean(window.TWOBARS_STATIC);
  const VALID_LENSES = new Set(["game", "600", "900", "1200", "1500", "1800", "2100", "2400"]);
  const DEFAULT_BLANK_LENS = "1500";
  const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  const MISS_BAR_COLOR = "#6f8296";
  const TOUGH_MISS_THRESHOLD = 20;

  const TOP_DRAWERS = [
    { drawerId: "helpDrawer", btnId: "toggleHelpBtn" },
    { drawerId: "showcaseDrawer", btnId: "toggleShowcaseBtn" },
    { drawerId: "importDrawer", btnId: "toggleImportBtn" },
  ];

  const state = {
    samples: [],
    activeSampleId: null,
    game: null,
    plyIdx: 0, // 0 = before move 1; k = after move k-1 (plies.length = after final move)
    flipped: false,
    lens: DEFAULT_BLANK_LENS,
    deepDive: false,
    showEval: true,
    showMiss: true,
    searchPreset: "balanced",
    fullGameSearchPreset: "balanced",
    searchOverridden: false,
    liveOverrides: new Map(),
    evalLines: 3,

    // Interactive board selection / drag
    selectedSq: null,
    legalDests: {}, // fromSq -> [{ to, promotion, san, uci }]
    pendingPromo: null, // { from, to, color }

    // Live variation branched from a loaded game (null when on main line or scratch game)
    variation: null,

    // Live engine async coordination
    liveRunSeq: 0,
    liveAbortCtrl: null,
    livePreview: null, // { eval_str, wp_white, wp_mover, depth } while Stage 1 streams
    liveBusyMsg: "",
    missBusyMsg: "",
    timelineHoverIdx: null,
    fullGameAbortCtrl: null,
    fullGameRunning: false,
    fullGamePaused: false,
    fullGameStartedAt: null,
    fullGameDoneAtStart: 0,
    fullGameModalPending: null, // { mode: "import", liveGame } | { mode: "existing" }
  };

  const FALLBACK_SEARCH_PRESETS = {
    fast:     { label: "100k nodes", nodesMain: 100_000,   nodesAux: 25_000,  nodesChildMain: 50_000,  nodesChildAux: 15_000 },
    balanced: { label: "200k nodes", nodesMain: 200_000,   nodesAux: 50_000,  nodesChildMain: 90_000,  nodesChildAux: 25_000 },
    deep:     { label: "500k nodes", nodesMain: 500_000,   nodesAux: 100_000, nodesChildMain: 180_000, nodesChildAux: 45_000 },
    max:      { label: "1M nodes",   nodesMain: 1_000_000, nodesAux: 180_000, nodesChildMain: 300_000, nodesChildAux: 70_000 },
  };

  function getSearchConfig(presetKey = state.searchPreset) {
    const key = presetKey || state.searchPreset || "balanced";
    const eng = getEngine();
    if (eng && eng.searchPresets && eng.searchPresets[key]) {
      return eng.searchPresets[key];
    }
    return FALLBACK_SEARCH_PRESETS[key] || FALLBACK_SEARCH_PRESETS.balanced;
  }

  function formatEtaSeconds(totalSec) {
    const s = Math.max(1, Math.round(totalSec));
    if (s < 60) return `~${s}s left`;
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return rem > 0 ? `~${m}m ${rem}s left` : `~${m}m left`;
  }

  function formatDurationCompact(totalSec) {
    const s = Math.max(1, Math.round(totalSec));
    if (s < 5) return "<5s";
    if (s < 60) {
      const r = s >= 20 ? Math.round(s / 5) * 5 : s;
      return r >= 60 ? "1m" : `${r}s`;
    }
    if (s < 3600) {
      const rounded = s >= 120 ? Math.round(s / 30) * 30 : Math.round(s / 15) * 15;
      const m = Math.floor(rounded / 60);
      const rem = rounded % 60;
      if (m >= 60) return "1h";
      return rem > 0 ? `${m}m ${rem}s` : `${m}m`;
    }
    const totalMin = Math.round(s / 60);
    const h = Math.floor(totalMin / 60);
    const remM = totalMin % 60;
    return remM > 0 ? `${h}h ${remM}m` : `${h}h`;
  }

  function estimateFullGameRange(presetKey, plyCount) {
    const n = Math.max(1, Number(plyCount) || 1);
    const sc = getSearchConfig(presetKey);
    const eng = getEngine();
    const cal = eng && typeof eng.getSpeedCalibration === "function" ? eng.getSpeedCalibration() : null;

    if (cal && cal.npsMain > 0 && cal.npsAux > 0) {
      // Typical game averages ~3.0 extra human candidate checks outside top-8 MultiPV
      const secPerPly = (sc.nodesMain / cal.npsMain) + (3.0 * sc.nodesAux / cal.npsAux) + 0.05;
      return `~${formatDurationCompact(n * secPerPly)}`;
    }

    // Uncalibrated fallback: typical single-threaded browser WASM range (~150k–300k nps)
    const effNodesPerPly = sc.nodesMain + 3.0 * sc.nodesAux;
    const lowSec = n * (effNodesPerPly / 300_000 + 0.05);
    const highSec = n * (effNodesPerPly / 150_000 + 0.09);
    const loStr = formatDurationCompact(lowSec);
    const hiStr = formatDurationCompact(highSec);
    return loStr === hiStr ? `~${loStr}` : `~${loStr}–${hiStr}`;
  }

  function getFullGameEtaSuffix(done, total) {
    if (!state.fullGameRunning || !state.fullGameStartedAt) return "";
    const completedThisRun = done - (state.fullGameDoneAtStart || 0);
    const remaining = total - done;
    if (completedThisRun < 1 || remaining <= 0) return "";
    const elapsedSec = (performance.now() - state.fullGameStartedAt) / 1000;
    if (elapsedSec <= 0) return "";
    const estRemainingSec = (elapsedSec / completedThisRun) * remaining;
    return ` · ${formatEtaSeconds(estRemainingSec)}`;
  }

  function getEngine() {
    return window.TwoBarsLiveEngine || null;
  }

  function startSilentCalibrationIfIdle() {
    const eng = getEngine();
    if (!eng || typeof eng.calibrateSpeed !== "function") return;
    if (eng.getSpeedCalibration && eng.getSpeedCalibration()) return;
    if (state.fullGameRunning || state.liveAbortCtrl) return;
    eng.calibrateSpeed({ timeoutMs: 0 }).catch(() => {});
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function isAnyTopModalOpen() {
    return TOP_DRAWERS.some(({ drawerId }) => {
      const el = document.getElementById(drawerId);
      return Boolean(el && !el.classList.contains("hidden"));
    });
  }

  function setTopDrawer(targetDrawerId, forceState) {
    let openedImport = false;
    for (const { drawerId, btnId } of TOP_DRAWERS) {
      const el = document.getElementById(drawerId);
      const btn = document.getElementById(btnId);
      if (!el) continue;
      let open = false;
      if (drawerId === targetDrawerId) {
        open = typeof forceState === "boolean" ? forceState : el.classList.contains("hidden");
      }
      el.classList.toggle("hidden", !open);
      if (open && drawerId === "importDrawer") openedImport = true;
      if (btn) {
        btn.setAttribute("aria-expanded", String(open));
        if (btn.classList.contains("ctrl-btn")) {
          btn.classList.toggle("active-toggle", open);
        }
      }
    }
    if (openedImport) {
      startSilentCalibrationIfIdle();
      syncImportButtons();
      requestAnimationFrame(() => {
        const input = document.getElementById("importInput");
        if (input && window.innerWidth > 640) input.focus();
      });
    }
  }

  function syncUrlState() {
    try {
      if (!state.activeSampleId || state.variation) {
        if (!state.activeSampleId && window.location.search) {
          window.history.replaceState(null, "", window.location.pathname);
        }
        return;
      }
      const params = new URLSearchParams();
      params.set("game", state.activeSampleId);
      params.set("ply", String(state.plyIdx));
      if (state.lens !== "game") params.set("lens", state.lens);
      if (state.deepDive) params.set("deep", "1");
      window.history.replaceState(null, "", `${window.location.pathname}?${params.toString()}`);
    } catch (_e) {
      // Ignore in restricted environments
    }
  }

  // -------------------------------------------------------------------------
  // Active View Context Helper (Main Game vs. Variation vs. Empty Landing)
  // -------------------------------------------------------------------------

  function getActiveContext() {
    if (!state.game) {
      return {
        mode: "empty",
        fen: START_FEN,
        lastMoveUci: null,
        initialFen: START_FEN,
        movesBefore: [],
        plyObj: null,
        isEndState: false,
        isTerminalEnd: false,
        lastPly: null,
        isLiveSource: true,
        whiteElo: 1600,
        blackElo: 1600,
        tc: "rapid",
      };
    }

    const meta = state.game.meta;
    const initialFen = meta.initial_fen || START_FEN;

    if (state.variation) {
      const v = state.variation;
      const vIdx = v.idx; // 1..v.plies.length
      const prevMove = v.plies[vIdx - 1];
      const fen = prevMove.fen_after;
      const movesBefore = [...v.baseMovesUci, ...v.plies.slice(0, vIdx).map((p) => p.uci)];
      const slot = v.positions[vIdx] || null; // cached live position result AFTER v.plies[vIdx - 1]
      return {
        mode: "variation",
        fen,
        lastMoveUci: prevMove.uci,
        initialFen,
        movesBefore,
        plyObj: slot,
        isEndState: false,
        isTerminalEnd: false,
        lastPly: prevMove,
        isLiveSource: true,
        whiteElo: meta.white_elo || 1600,
        blackElo: meta.black_elo || 1600,
        tc: meta.tc || "rapid",
        setSlot: (res) => { v.positions[vIdx] = res; },
      };
    }

    const plies = state.game.plies;
    const isLiveGame = Boolean(state.game.is_live);
    const isScratch = Boolean(state.game.is_scratch);

    // Scratch game at ply 0 (no moves played yet) or tip after last move of scratch game
    if (isScratch) {
      const fen = state.plyIdx === 0 ? initialFen : plies[state.plyIdx - 1].fen_after;
      const lastMoveUci = state.plyIdx > 0 ? plies[state.plyIdx - 1].uci : null;
      const movesBefore = plies.slice(0, state.plyIdx).map((p) => p.uci);
      if (!state.game._tipPositions) state.game._tipPositions = {};
      const slot = state.plyIdx < plies.length ? plies[state.plyIdx] : (state.game._tipPositions[state.plyIdx] || null);
      return {
        mode: "scratch",
        fen,
        lastMoveUci,
        initialFen,
        movesBefore,
        plyObj: slot && slot.lenses ? slot : null,
        isEndState: false,
        isTerminalEnd: false,
        lastPly: plies.length ? plies[plies.length - 1] : null,
        isLiveSource: true,
        whiteElo: meta.white_elo || 1600,
        blackElo: meta.black_elo || 1600,
        tc: meta.tc || "rapid",
        playedUci: state.plyIdx < plies.length ? plies[state.plyIdx].uci : null,
        setSlot: (res) => {
          if (state.plyIdx < plies.length) {
            mergeLiveResultIntoPly(plies[state.plyIdx], res);
          } else {
            state.game._tipPositions[state.plyIdx] = res;
          }
        },
      };
    }

    // Main game (either precomputed showcase or live PGN/Lichess game)
    const isEndState = state.plyIdx >= plies.length;
    const lastPly = plies.length ? plies[plies.length - 1] : null;
    if (isEndState) {
      if (!state.game._tipPositions) state.game._tipPositions = {};
      const movesBefore = plies.map((p) => p.uci);
      const endFen = lastPly ? lastPly.fen_after : initialFen;
      const eng = getEngine();
      let terminalReason = null;
      if (lastPly && (lastPly.played_eval_str === "#" || (lastPly.san && lastPly.san.endsWith("#")))) {
        terminalReason = "checkmate";
      } else if (eng && typeof eng.getTerminalDrawReason === "function") {
        terminalReason = eng.getTerminalDrawReason(initialFen, movesBefore, false);
      } else if (window.TwoBarsChess) {
        try {
          const c = new window.TwoBarsChess(endFen);
          if (c.isCheckmate()) terminalReason = "checkmate";
          else if (c.isStalemate()) terminalReason = "stalemate";
          else if (c.isInsufficientMaterial()) terminalReason = "insufficient";
          else if (typeof c.isDrawByFiftyMoves === "function" && c.isDrawByFiftyMoves()) terminalReason = "fifty_move";
        } catch {}
      }
      const isTerminalEnd = Boolean(terminalReason);

      if (!isLiveGame && !state.searchOverridden && state.game.end_position && state.game.end_position.lenses) {
        return {
          mode: "game_end",
          fen: endFen,
          lastMoveUci: lastPly ? lastPly.uci : null,
          initialFen,
          movesBefore,
          plyObj: state.game.end_position,
          isEndState: true,
          isTerminalEnd: isTerminalEnd || state.game.end_position.n_legal === 0 || Boolean(state.game.end_position.draw_reason),
          terminalReason: terminalReason || state.game.end_position.draw_reason || (state.game.end_position.n_legal === 0 ? "stalemate" : null),
          lastPly,
          isLiveSource: false,
          whiteElo: meta.white_elo || 1600,
          blackElo: meta.black_elo || 1600,
          tc: meta.tc || "rapid",
          setSlot: (res) => { state.game._tipPositions[plies.length] = res; },
        };
      }

      const ovKey = `end@${state.searchPreset}`;
      const endSlot = !isLiveGame && state.searchOverridden
        ? (state.liveOverrides.get(ovKey) || null)
        : (state.game._tipPositions[plies.length] || null);
      return {
        mode: "game_end",
        fen: endFen,
        lastMoveUci: lastPly ? lastPly.uci : null,
        initialFen,
        movesBefore,
        plyObj: endSlot,
        isEndState: true,
        isTerminalEnd,
        terminalReason,
        lastPly,
        isLiveSource: isLiveGame || state.searchOverridden || !isTerminalEnd,
        whiteElo: meta.white_elo || 1600,
        blackElo: meta.black_elo || 1600,
        tc: meta.tc || "rapid",
        setSlot: (res) => {
          if (!isLiveGame && state.searchOverridden) state.liveOverrides.set(ovKey, res);
          else state.game._tipPositions[plies.length] = res;
        },
      };
    }

    const plyObj = plies[state.plyIdx];
    const prevObj = state.plyIdx > 0 ? plies[state.plyIdx - 1] : null;
    const movesBefore = plies.slice(0, state.plyIdx).map((p) => p.uci);

    // If user explicitly changed SEARCH on a precomputed showcase or Full-Game-analyzed game,
    // use an isolated live override slot at that node budget so the underlying sweep stays intact.
    if ((!isLiveGame || state.game.full_game_preset) && state.searchOverridden) {
      const ovKey = `${state.plyIdx}@${state.searchPreset}`;
      const ovObj = state.liveOverrides.get(ovKey) || null;
      return {
        mode: "game",
        fen: plyObj.fen,
        lastMoveUci: prevObj ? prevObj.uci : null,
        initialFen,
        movesBefore,
        plyObj: ovObj,
        rawPlyObj: plyObj,
        isEndState: false,
        lastPly,
        isLiveSource: true,
        whiteElo: meta.white_elo || 1600,
        blackElo: meta.black_elo || 1600,
        tc: meta.tc || "rapid",
        playedUci: plyObj.uci,
        setSlot: (res) => { state.liveOverrides.set(ovKey, res); },
      };
    }

    return {
      mode: "game",
      fen: plyObj.fen,
      lastMoveUci: prevObj ? prevObj.uci : null,
      initialFen,
      movesBefore,
      plyObj: plyObj.lenses ? plyObj : null,
      rawPlyObj: plyObj,
      isEndState: false,
      lastPly,
      isLiveSource: isLiveGame,
      whiteElo: meta.white_elo || 1600,
      blackElo: meta.black_elo || 1600,
      tc: meta.tc || "rapid",
      playedUci: plyObj.uci,
      setSlot: (res) => { mergeLiveResultIntoPly(plyObj, res); },
    };
  }

  function drawReasonMessage(reason) {
    switch (reason) {
      case "checkmate": return "Checkmate";
      case "stalemate": return "Stalemate";
      case "insufficient": return "Draw by insufficient material";
      case "fivefold": return "Draw by fivefold repetition";
      case "seventy_five_move": return "Draw by 75-move rule";
      case "fifty_move": return "Draw by 50-move rule";
      case "fifty_move_claimable": return "50-move draw claimable";
      case "threefold": return "Draw by threefold repetition";
      default: return "Game over";
    }
  }

  function isAllLegalSafe(plyObj, ld) {
    if (!plyObj) return false;
    if (plyObj.no_miss_possible) return true;
    const nLegal = plyObj.n_legal;
    if (!nLegal || nLegal <= 1) return false;
    const cands = ld && Array.isArray(ld.candidates) ? ld.candidates : null;
    if (!cands || cands.length < nLegal) return false;
    return cands.every((c) => Number(c.loss) < 10.0);
  }

  function mergeLiveResultIntoPly(plyObj, res, presetKey = state.searchPreset, fromFullGame = false) {
    plyObj.wp_mover = res.wp_mover;
    plyObj.wp_white = res.wp_white;
    plyObj.eval_str = res.eval_str;
    plyObj.cp_white = res.cp_white;
    plyObj.best_uci = res.best_uci;
    plyObj.best_san = res.best_san;
    plyObj.n_legal = res.n_legal;
    plyObj.draw_reason = res.draw_reason || null;
    plyObj.no_miss_possible = Boolean(res.no_miss_possible);
    plyObj.top_lines = res.top_lines || [];
    plyObj.lenses = res.lenses;
    plyObj._live = true;
    plyObj._searchPreset = presetKey;
    plyObj._fromFullGame = Boolean(fromFullGame);
    plyObj._missAfterCount = res._missAfterCount || 0;
    plyObj._missAfterDoneUcis = res._missAfterDoneUcis || new Set();
    plyObj._deepMissAfterLenses = res._deepMissAfterLenses || new Set();

    // Derive played_loss & played_eval_str from candidates if present
    const gCands = res.lenses && res.lenses.game ? res.lenses.game.candidates : [];
    const hit = gCands.find((c) => c.uci === plyObj.uci);
    if (hit) {
      plyObj.played_loss = hit.loss;
      plyObj.played_eval_str = hit.eval || res.eval_str;
      plyObj.move_accuracy = Math.round(moveAccuracyLichess(hit.loss) * 10) / 10;
    } else if (plyObj.draw_reason) {
      plyObj.played_loss = 0.0;
      plyObj.played_eval_str = formatDisplayEval(res.eval_str) || "0.00";
      plyObj.move_accuracy = 100.0;
    }
  }

  function linkPlayedMissAfter(prevPly, nextPly) {
    if (!prevPly || !prevPly.lenses || !prevPly.uci || !nextPly || !nextPly.lenses) return;
    if (!nextPly._fromFullGame && prevPly._searchPreset && nextPly._searchPreset && prevPly._searchPreset !== nextPly._searchPreset) return;
    const playedUci = prevPly.uci;
    const byLens = {};
    for (const lkey of Object.keys(prevPly.lenses)) {
      const nld = nextPly.lenses[lkey] || nextPly.lenses.game;
      byLens[lkey] = isValidMissPly(nextPly, nld) ? nld.mover_blunder_chance : null;
      const pLens = prevPly.lenses[lkey];
      if (pLens && Array.isArray(pLens.candidates)) {
        const hit = pLens.candidates.find((c) => c.uci === playedUci);
        if (hit) hit.miss_after = byLens[lkey];
      }
    }
    if (Array.isArray(prevPly.top_lines)) {
      const lineHit = prevPly.top_lines.find((ln) => ln.uci === playedUci);
      if (lineHit) lineHit.miss_after_by_lens = byLens;
    }
    if (!prevPly._missAfterDoneUcis) prevPly._missAfterDoneUcis = new Set();
    prevPly._missAfterDoneUcis.add(playedUci);
  }

  function linkAdjacentPlyOutcomes(plies, idx) {
    if (!Array.isArray(plies) || !plies.length) return;
    // Link ply[idx - 1] -> ply[idx]
    if (idx > 0 && idx < plies.length && plies[idx - 1].wp_mover !== null && plies[idx].wp_white !== null) {
      const prev = plies[idx - 1];
      const cur = plies[idx];
      const prevMoverWpAfter = prev.mover === "w" ? cur.wp_white : 100.0 - cur.wp_white;
      prev.played_loss = Math.round(Math.max(0.0, prev.wp_mover - prevMoverWpAfter) * 100) / 100;
      prev.played_eval_str = cur.eval_str;
      prev.move_accuracy = Math.round(moveAccuracyLichess(prev.played_loss) * 10) / 10;
      linkPlayedMissAfter(prev, cur);
    }
    // Link ply[idx] -> ply[idx + 1] (or tip/end position for the final ply)
    if (idx >= 0 && idx + 1 < plies.length && plies[idx].wp_mover !== null && plies[idx + 1].wp_white !== null) {
      const cur = plies[idx];
      const nxt = plies[idx + 1];
      const curMoverWpAfter = cur.mover === "w" ? nxt.wp_white : 100.0 - nxt.wp_white;
      cur.played_loss = Math.round(Math.max(0.0, cur.wp_mover - curMoverWpAfter) * 100) / 100;
      cur.played_eval_str = nxt.eval_str;
      cur.move_accuracy = Math.round(moveAccuracyLichess(cur.played_loss) * 10) / 10;
      linkPlayedMissAfter(cur, nxt);
    } else if (idx === plies.length - 1 && plies[idx].wp_mover !== null && state.game && state.game._tipPositions && state.game._tipPositions[plies.length]) {
      const cur = plies[idx];
      const endRes = state.game._tipPositions[plies.length];
      if (endRes.wp_white !== null && endRes.wp_white !== undefined) {
        const curMoverWpAfter = cur.mover === "w" ? endRes.wp_white : 100.0 - endRes.wp_white;
        cur.played_loss = Math.round(Math.max(0.0, cur.wp_mover - curMoverWpAfter) * 100) / 100;
        cur.played_eval_str = endRes.eval_str;
        cur.move_accuracy = Math.round(moveAccuracyLichess(cur.played_loss) * 10) / 10;
        linkPlayedMissAfter(cur, endRes);
      }
    }
  }

  function markVisitedPly(game, idx) {
    if (!game || !game.is_live) return;
    if (!game._visitedPlies) game._visitedPlies = new Set();
    if (idx >= 0 && idx < (game.plies || []).length) {
      game._visitedPlies.add(idx);
    }
  }

  function getPendingTimelinePlies() {
    if (!state.game || !state.game.is_live || state.variation || state.fullGameRunning) return [];
    const plies = state.game.plies || [];
    const out = [];
    if (state.game.is_scratch) {
      for (let i = 0; i < plies.length; i++) {
        if (!plies[i].lenses) out.push(i);
      }
      return out;
    }
    const visited = state.game._visitedPlies;
    if (!visited) return out;
    for (const i of Array.from(visited).sort((a, b) => a - b)) {
      if (i >= 0 && i < plies.length && !plies[i].lenses) out.push(i);
    }
    return out;
  }

  function moveAccuracyLichess(lossWp) {
    const val = 103.1668 * Math.exp(-0.04354 * Math.max(0.0, lossWp)) - 3.1669;
    return Math.max(0.0, Math.min(100.0, val));
  }

  function formatClock(sec) {
    if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return null;
    const total = Math.max(0, Math.floor(Number(sec)));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad = (n) => String(n).padStart(2, "0");
    return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
  }

  function clocksAtPly(plyIdx) {
    const plies = state.game ? state.game.plies : [];
    let w = null;
    let b = null;
    for (let i = Math.min(plyIdx, plies.length) - 1; i >= 0; i--) {
      const p = plies[i];
      if (p.clock === null || p.clock === undefined) continue;
      if (p.mover === "w" && w === null) w = p.clock;
      if (p.mover === "b" && b === null) b = p.clock;
      if (w !== null && b !== null) break;
    }
    if (w === null) {
      const firstW = plies.find((p) => p.mover === "w" && p.clock !== null && p.clock !== undefined);
      if (firstW) w = firstW.clock;
    }
    if (b === null) {
      const firstB = plies.find((p) => p.mover === "b" && p.clock !== null && p.clock !== undefined);
      if (firstB) b = firstB.clock;
    }
    return { w, b };
  }

  function formatDisplayEval(evalStr) {
    if (evalStr === null || evalStr === undefined) return "";
    const s = String(evalStr).trim();
    if (s === "+0.00" || s === "-0.00" || s === "+0.0" || s === "-0.0") return "0.00";
    return s;
  }

  function formatEvalBarLabel(evalStr) {
    const s = formatDisplayEval(evalStr);
    const m = /^([+-])(\d+\.\d+)$/.exec(s);
    if (m) {
      const num = Number(m[2]);
      if (num >= 100.0) return `${m[1]}${Math.round(num)}`;
      if (num >= 10.0) return `${m[1]}${num.toFixed(1)}`;
    }
    return s;
  }

  function wpWhiteToEvalStr(wpWhite) {
    if (wpWhite >= 99.6) return "+9.99";
    if (wpWhite <= 0.4) return "-9.99";
    const cp = -Math.log(100.0 / wpWhite - 1.0) / 0.00368208;
    if (Math.abs(cp) < 0.5) return "0.00";
    const absStr = Math.abs(cp / 100.0).toFixed(2);
    if (absStr === "0.00") return "0.00";
    return `${cp > 0 ? "+" : "-"}${absStr}`;
  }

  function parseFenBoard(fen) {
    const rows = fen.split(" ")[0].split("/");
    return rows.map((row) => {
      const out = [];
      for (const ch of row) {
        if (ch >= "1" && ch <= "8") {
          for (let k = 0; k < Number(ch); k++) out.push(null);
        } else {
          const color = ch === ch.toUpperCase() ? "w" : "b";
          out.push(color + ch.toUpperCase());
        }
      }
      return out;
    });
  }

  function uciToCoords(uci) {
    if (!uci || uci.length < 4) return null;
    return {
      f1: uci.charCodeAt(0) - 97,
      r1: 8 - Number(uci[1]),
      f2: uci.charCodeAt(2) - 97,
      r2: 8 - Number(uci[3]),
    };
  }

  function sqName(r, f) {
    return "abcdefgh"[f] + String(8 - r);
  }

  // -------------------------------------------------------------------------
  // Interactive Board Rendering (Click-to-Move + Pointer Drag + Promotion)
  // -------------------------------------------------------------------------

  function refreshLegalDests(fen) {
    const eng = getEngine();
    if (!eng) {
      state.legalDests = {};
      return;
    }
    try {
      state.legalDests = eng.getLegalDestinations(fen);
    } catch (_e) {
      state.legalDests = {};
    }
  }

  function renderBoard(fen, lastMoveUci) {
    refreshLegalDests(fen);
    const grid = document.getElementById("boardGrid");
    const mat = parseFenBoard(fen);
    const prevMove = lastMoveUci ? uciToCoords(lastMoveUci) : null;
    const files = "abcdefgh";
    const selectedTargets = state.selectedSq && state.legalDests[state.selectedSq]
      ? new Set(state.legalDests[state.selectedSq].map((m) => m.to))
      : null;

    let html = "";
    for (let vr = 0; vr < 8; vr++) {
      for (let vc = 0; vc < 8; vc++) {
        const r = state.flipped ? 7 - vr : vr;
        const f = state.flipped ? 7 - vc : vc;
        const sq = sqName(r, f);
        const isLight = (r + f) % 2 === 0;
        const isLast = prevMove && ((prevMove.r1 === r && prevMove.f1 === f) || (prevMove.r2 === r && prevMove.f2 === f));
        const piece = mat[r][f];
        const isMovable = Boolean(piece && state.legalDests[sq] && state.legalDests[sq].length > 0);
        const isSelected = state.selectedSq === sq;
        const isTarget = Boolean(selectedTargets && selectedTargets.has(sq));
        const targetClass = isTarget ? (piece ? "legal-capture" : "legal-dest") : "";
        const rankCoord = vc === 7 ? `<span class="coord-rank">${8 - r}</span>` : "";
        const fileCoord = vr === 7 ? `<span class="coord-file">${files[f]}</span>` : "";
        const pieceSvg = piece && window.CHESS_PIECES_SVG[piece] ? window.CHESS_PIECES_SVG[piece] : "";

        html += `<div class="sq ${isLight ? "light" : "dark"} ${isLast ? "last-move" : ""} ${isMovable ? "movable" : ""} ${isSelected ? "selected" : ""} ${targetClass}" data-sq="${sq}" data-piece="${piece || ""}">${rankCoord}${fileCoord}${pieceSvg}</div>`;
      }
    }
    grid.innerHTML = html;
  }

  function hidePromoPicker() {
    state.pendingPromo = null;
    const el = document.getElementById("promoOverlay");
    el.classList.add("hidden");
    el.innerHTML = "";
  }

  function showPromoPicker(fromSq, toSq, color) {
    state.pendingPromo = { from: fromSq, to: toSq, color };
    const el = document.getElementById("promoOverlay");
    const pieces = ["q", "r", "b", "n"];
    el.innerHTML =
      `<div class="promo-picker">` +
      pieces
        .map((p) => {
          const key = color + p.toUpperCase();
          return `<button class="promo-choice" type="button" data-promo="${p}">${window.CHESS_PIECES_SVG[key] || p.toUpperCase()}</button>`;
        })
        .join("") +
      `</div>`;
    el.classList.remove("hidden");
    el.querySelectorAll(".promo-choice").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const promo = btn.dataset.promo;
        hidePromoPicker();
        commitUserMove(fromSq, toSq, promo);
      });
    });
  }

  function attemptBoardMove(fromSq, toSq) {
    const dests = state.legalDests[fromSq] || [];
    const matching = dests.filter((m) => m.to === toSq);
    if (!matching.length) return false;

    // Check if promotion choice is needed
    if (matching.length > 1 && matching[0].promotion) {
      const ctx = getActiveContext();
      const color = ctx.fen.split(" ")[1] || "w";
      showPromoPicker(fromSq, toSq, color);
      return true;
    }
    commitUserMove(fromSq, toSq, matching[0].promotion || undefined);
    return true;
  }

  function commitUserMove(fromSq, toSq, promotion) {
    const eng = getEngine();
    if (!eng) return;
    const ctx = getActiveContext();
    const mv = eng.tryMove(ctx.fen, fromSq, toSq, promotion);
    if (!mv) return;

    state.selectedSq = null;
    hidePromoPicker();
    cancelActiveLiveWork();

    // Case 1: Empty landing page -> create a live interactive scratch game!
    if (!state.game) {
      const chosenElo = state.lens !== "game" ? Number(state.lens) : Number(DEFAULT_BLANK_LENS);
      state.game = eng.createScratchGame(chosenElo, chosenElo, "rapid", START_FEN);
      state.activeSampleId = null;
      state.plyIdx = 0;
    }

    // Case 2: Scratch interactive game -> preserve already-computed eval for this ply before appending move
    if (state.game.is_scratch) {
      const prevTip = state.game._tipPositions ? state.game._tipPositions[state.plyIdx] : null;
      state.game.plies = state.game.plies.slice(0, state.plyIdx);
      state.game._tipPositions = {};
      const stub = makeLivePlyStub(state.game.plies.length, mv, state.game.meta);
      if (prevTip && prevTip.lenses) {
        mergeLiveResultIntoPly(stub, prevTip);
      }
      state.game.plies.push(stub);
      linkAdjacentPlyOutcomes(state.game.plies, state.game.plies.length - 1);
      state.plyIdx = state.game.plies.length;
      renderAll();
      scheduleLiveAnalysis();
      return;
    }

    // Case 3: Inside an existing variation -> extend/truncate variation
    if (state.variation) {
      const v = state.variation;
      v.plies = v.plies.slice(0, v.idx);
      const nextPositions = {};
      for (let k = 0; k <= v.idx; k++) {
        if (v.positions[k]) nextPositions[k] = v.positions[k];
      }
      v.positions = nextPositions;
      v.plies.push(makeLivePlyStub(v.branchPly + v.plies.length, mv, state.game.meta));
      v.idx = v.plies.length;
      renderAll();
      scheduleLiveAnalysis();
      return;
    }

    // Case 4: On main line of a loaded game (showcase or PGN)
    // If the user played the exact next main-game move, simply advance the main line!
    if (state.plyIdx < state.game.plies.length && state.game.plies[state.plyIdx].uci === mv.uci) {
      goToPly(state.plyIdx + 1);
      return;
    }

    // Otherwise, open a clean live variation anchored at state.plyIdx!
    const prevMain = state.plyIdx > 0 ? state.game.plies[state.plyIdx - 1] : null;
    const branchLabel = prevMain
      ? `${prevMain.move_num}${prevMain.mover === "w" ? "." : "..."} ${prevMain.san}`
      : "Start";
    const baseMovesUci = state.game.plies.slice(0, state.plyIdx).map((p) => p.uci);
    state.variation = {
      branchPly: state.plyIdx,
      branchLabel,
      baseMovesUci,
      plies: [makeLivePlyStub(state.plyIdx, mv, state.game.meta)],
      positions: {},
      idx: 1,
    };
    renderAll();
    scheduleLiveAnalysis();
  }

  function makeLivePlyStub(plyIndex, mv, meta) {
    return {
      ply: plyIndex,
      move_num: mv.moveNum,
      mover: mv.mover,
      mover_elo: mv.mover === "w" ? meta.white_elo : meta.black_elo,
      tc: meta.tc || "rapid",
      fen: mv.fenBefore,
      fen_after: mv.fenAfter,
      uci: mv.uci,
      san: mv.san,
      clock: null,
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
    };
  }

  function exitVariation(targetPly) {
    if (!state.variation) return;
    const backPly = typeof targetPly === "number" ? targetPly : state.variation.branchPly;
    state.variation = null;
    state.selectedSq = null;
    hidePromoPicker();
    goToPly(backPly);
  }

  function attachBoardPointerHandlers() {
    const grid = document.getElementById("boardGrid");
    let dragState = null;

    grid.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      if (state.pendingPromo) return;
      const sqEl = e.target.closest(".sq");
      if (!sqEl) return;
      const sq = sqEl.dataset.sq;
      const piece = sqEl.dataset.piece;

      // If a square is already selected and user clicks a legal target -> play move immediately!
      if (state.selectedSq && sq !== state.selectedSq && attemptBoardMove(state.selectedSq, sq)) {
        return;
      }

      // If clicking a movable piece -> select + arm drag
      if (piece && state.legalDests[sq] && state.legalDests[sq].length > 0) {
        e.preventDefault();
        const wasAlreadySelected = state.selectedSq === sq;
        state.selectedSq = sq;
        const ctx = getActiveContext();
        renderBoard(ctx.fen, ctx.lastMoveUci);

        const freshOriginEl = grid.querySelector(`.sq[data-sq="${sq}"]`);
        const sqRect = freshOriginEl ? freshOriginEl.getBoundingClientRect() : sqEl.getBoundingClientRect();
        dragState = {
          fromSq: sq,
          piece,
          startX: e.clientX,
          startY: e.clientY,
          dragging: false,
          wasAlreadySelected,
          size: sqRect.width,
          ghost: null,
          originEl: freshOriginEl,
        };
      } else {
        // Clicked empty/opponent square -> clear selection
        if (state.selectedSq) {
          state.selectedSq = null;
          const ctx = getActiveContext();
          renderBoard(ctx.fen, ctx.lastMoveUci);
        }
      }
    });

    window.addEventListener("pointermove", (e) => {
      if (!dragState) return;
      const dx = e.clientX - dragState.startX;
      const dy = e.clientY - dragState.startY;
      if (!dragState.dragging && Math.hypot(dx, dy) > 5) {
        dragState.dragging = true;
        if (dragState.originEl) dragState.originEl.classList.add("dragging-origin");
        const ghost = document.createElement("div");
        ghost.className = "drag-ghost";
        ghost.style.width = `${dragState.size}px`;
        ghost.style.height = `${dragState.size}px`;
        ghost.innerHTML = window.CHESS_PIECES_SVG[dragState.piece] || "";
        document.body.appendChild(ghost);
        dragState.ghost = ghost;
      }
      if (dragState.dragging && dragState.ghost) {
        dragState.ghost.style.left = `${e.clientX}px`;
        dragState.ghost.style.top = `${e.clientY}px`;
      }
    });

    const endDrag = (e) => {
      if (!dragState) return;
      const ds = dragState;
      dragState = null;

      if (ds.ghost) ds.ghost.remove();
      if (ds.originEl) ds.originEl.classList.remove("dragging-origin");

      if (ds.dragging) {
        const elUnder = document.elementFromPoint(e.clientX, e.clientY);
        const targetSqEl = elUnder && elUnder.closest ? elUnder.closest(".sq") : null;
        const toSq = targetSqEl ? targetSqEl.dataset.sq : null;
        if (toSq && toSq !== ds.fromSq && attemptBoardMove(ds.fromSq, toSq)) {
          return;
        }
        // Dropped back on origin or invalid square -> clear selection cleanly
        state.selectedSq = null;
        const ctx = getActiveContext();
        renderBoard(ctx.fen, ctx.lastMoveUci);
      } else if (ds.wasAlreadySelected) {
        // Second click on same piece -> deselect
        state.selectedSq = null;
        const ctx = getActiveContext();
        renderBoard(ctx.fen, ctx.lastMoveUci);
      }
    };

    window.addEventListener("pointerup", endDrag);
    window.addEventListener("pointercancel", endDrag);
  }

  // -------------------------------------------------------------------------
  // Eval & Miss Bars, Engine Header, Caption, Move List, Deep-Dive
  // -------------------------------------------------------------------------

  function setEvalBar(wpWhite, evalText) {
    const barEl = document.querySelector(".eval-bar");
    const fillEl = document.getElementById("evalWhiteFill");
    const scoreLbl = document.getElementById("evalScoreLabel");
    if (!state.showEval) {
      barEl.classList.add("bar-off");
      fillEl.style.height = "0%";
      scoreLbl.textContent = "";
      return;
    }
    barEl.classList.remove("bar-off");
    if (!state.flipped) {
      fillEl.style.bottom = "0";
      fillEl.style.top = "auto";
      fillEl.style.height = `${wpWhite}%`;
    } else {
      fillEl.style.top = "0";
      fillEl.style.bottom = "auto";
      fillEl.style.height = `${wpWhite}%`;
    }
    scoreLbl.textContent = formatEvalBarLabel(evalText);
    const whiteWinning = wpWhite >= 50;
    const placeBottom = (!state.flipped && whiteWinning) || (state.flipped && !whiteWinning);
    scoreLbl.classList.toggle("eval-num-bot", placeBottom);
    scoreLbl.classList.toggle("eval-num-top", !placeBottom);
    scoreLbl.style.color = whiteWinning ? "#111827" : "#f8fafc";
  }

  function gameHasElo(game) {
    if (!game || game.is_scratch) return false;
    const m = game.meta || {};
    if (typeof m.has_game_elo === "boolean") return m.has_game_elo;
    return Boolean(m.white_elo || m.black_elo);
  }

  function formatNodeBudget(n) {
    const num = Number(n) || 300_000;
    if (num >= 1_000_000) {
      const m = num / 1_000_000;
      return `${Number.isInteger(m) ? m : m.toFixed(1)}M nodes`;
    }
    return `${Math.round(num / 1000)}k nodes`;
  }

  function syncEngineHeaderLines(ctx) {
    const evalLine = document.getElementById("evalEngineLine");
    const missLine = document.getElementById("missEngineLine");
    if (evalLine) evalLine.classList.toggle("line-off", !state.showEval);
    if (missLine) missLine.classList.toggle("line-off", !state.showMiss);

    const isLive = !ctx || ctx.isLiveSource;
    const isFullGamePly = Boolean(
      isLive && !state.variation && !state.searchOverridden &&
      ctx && ctx.plyObj && ctx.plyObj._fromFullGame && ctx.plyObj._searchPreset
    );
    const activePresetKey = isFullGamePly
      ? ctx.plyObj._searchPreset
      : (isLive && !state.variation && !state.searchOverridden && state.game && state.game.full_game_preset && state.fullGameRunning
          ? state.game.full_game_preset
          : state.searchPreset);
    const sc = getSearchConfig(activePresetKey);
    const cachedNodesLabel = formatNodeBudget((state.game && state.game.precomputed_nodes) || 300_000);
    const evalSpec = isLive ? `Stockfish 19 Lite · ${sc.label}` : `Stockfish 19 · ${cachedNodesLabel}`;
    const missModel = isLive ? "Maia-3 5M" : "Maia-3 23M";

    document.getElementById("evalSpecText").textContent = evalSpec;
    document.getElementById("missModelText").textContent = missModel;
    const cachedBadge = document.getElementById("cachedBadge");
    if (cachedBadge) cachedBadge.classList.toggle("hidden", isLive);

    const evalEngSel = document.getElementById("evalEngineSelect");
    if (evalEngSel) {
      const label = isLive ? "Stockfish 19 Lite" : "Stockfish 19 (Cached)";
      if (evalEngSel.options[0]) evalEngSel.options[0].textContent = label;
    }
    const missEngSel = document.getElementById("missEngineSelect");
    if (missEngSel) {
      const label = isLive ? "Maia-3 5M" : "Maia-3 23M (Cached)";
      if (missEngSel.options[0]) missEngSel.options[0].textContent = label;
    }

    const statusTag = document.getElementById("liveStatusTag");
    if (state.liveBusyMsg) {
      statusTag.innerHTML = `<span class="miss-spinner miss-spinner-sm" aria-hidden="true"></span><span>${escapeHtml(state.liveBusyMsg)}</span>`;
      statusTag.classList.remove("hidden");
    } else {
      statusTag.innerHTML = "";
      statusTag.classList.add("hidden");
    }

    const missStatusTag = document.getElementById("missLiveStatusTag");
    if (missStatusTag) {
      if (state.missBusyMsg) {
        missStatusTag.innerHTML = `<span class="miss-spinner miss-spinner-sm" aria-hidden="true"></span><span>${escapeHtml(state.missBusyMsg)}</span>`;
        missStatusTag.classList.remove("hidden");
      } else {
        missStatusTag.innerHTML = "";
        missStatusTag.classList.add("hidden");
      }
    }

    // Keep MISS Elo dropdown aligned with whether the current game actually has player ratings
    const hasGameElo = gameHasElo(state.game);
    if (!hasGameElo && state.lens === "game") {
      state.lens = DEFAULT_BLANK_LENS;
    }
    const eloSelect = document.getElementById("eloSelect");
    if (eloSelect) {
      let gameOpt = eloSelect.querySelector('option[value="game"]');
      if (hasGameElo) {
        if (!gameOpt) {
          gameOpt = document.createElement("option");
          gameOpt.value = "game";
          eloSelect.insertBefore(gameOpt, eloSelect.firstChild);
        }
        gameOpt.textContent = "Game Elo (default)";
      } else if (gameOpt) {
        gameOpt.remove();
      }
      const opt1500 = eloSelect.querySelector('option[value="1500"]');
      if (opt1500) {
        opt1500.textContent = hasGameElo ? "1500 Elo" : "1500 Elo (default)";
      }
      if (eloSelect.value !== state.lens) eloSelect.value = state.lens;
    }

    const lensText =
      state.lens === "game"
        ? "Game Elo"
        : `${state.lens === "2400" ? "2400+" : state.lens} Elo`;
    document.getElementById("activeLensBadge").textContent = lensText;

    // Keep SEARCH dropdown aligned with cached showcase or live node budget
    const searchSel = document.getElementById("searchPresetSelect");
    if (searchSel) {
      const canUseCache = Boolean(state.game && !state.game.is_live && !state.variation);
      let cachedOpt = searchSel.querySelector('option[value="cached"]');
      if (canUseCache) {
        if (!cachedOpt) {
          cachedOpt = document.createElement("option");
          cachedOpt.value = "cached";
          searchSel.insertBefore(cachedOpt, searchSel.firstChild);
        }
        cachedOpt.textContent = `Cached (${cachedNodesLabel})`;
        const targetVal = state.searchOverridden ? state.searchPreset : "cached";
        if (searchSel.value !== targetVal) searchSel.value = targetVal;
      } else {
        if (cachedOpt) cachedOpt.remove();
        if (searchSel.value !== state.searchPreset) searchSel.value = state.searchPreset;
      }
    }
  }

  function buildFallbackTopLines(plyObj) {
    if (!plyObj || !plyObj.lenses) return [];
    const ld = plyObj.lenses[state.lens] || plyObj.lenses.game;
    if (!ld || !ld.candidates || !ld.candidates.length) return [];
    const moveNum = Number((plyObj.fen || "").split(" ")[5]) || 1;
    const prefix = plyObj.mover === "w" ? `${moveNum}. ` : `${moveNum}... `;
    return ld.candidates
      .slice()
      .sort((a, b) => a.loss - b.loss)
      .map((c) => ({
        uci: c.uci,
        san: c.san,
        eval: c.eval || plyObj.eval_str || "—",
        loss: c.loss,
        pv_san: `${prefix}${c.san}`,
        miss_after_by_lens: c.miss_after !== null && c.miss_after !== undefined ? { [state.lens]: c.miss_after } : null,
      }));
  }

  function renderEngineLines(ctx) {
    const box = document.getElementById("engineLinesBox");
    if (!box) return;

    const showAnyBar = state.showEval || state.showMiss;
    const isFinishedEnd = Boolean(ctx.isTerminalEnd);
    if (!state.game || state.evalLines <= 0 || !showAnyBar || isFinishedEnd) {
      box.classList.add("hidden");
      box.innerHTML = "";
      return;
    }

    const plyObj = ctx.plyObj;
    box.classList.remove("hidden");

    if (!plyObj || !plyObj.lenses) {
      box.innerHTML = `<div class="pv-line-loading"><span class="miss-spinner" aria-hidden="true"></span><span>Computing top ${state.evalLines} lines</span></div>`;
      return;
    }

    const rawLines = Array.isArray(plyObj.top_lines) && plyObj.top_lines.length
      ? plyObj.top_lines
      : buildFallbackTopLines(plyObj);
    const rows = rawLines.slice(0, state.evalLines);
    if (!rows.length) {
      box.classList.add("hidden");
      box.innerHTML = "";
      return;
    }

    const isStreamingMiss = state.showMiss && !plyObj.precomputed_miss_after && (plyObj._missAfterCount || 0) < state.evalLines;
    box.innerHTML = rows
      .map((ln) => {
        const evalStr = formatDisplayEval(ln.eval) || "—";
        const evalHtml = state.showEval
          ? `<span class="pv-eval" title="EVAL AFTER ${escapeHtml(ln.san)}: ${escapeHtml(evalStr)}">${escapeHtml(evalStr)}</span>`
          : "";
        let missHtml = "";
        if (state.showMiss) {
          const byLens = ln.miss_after_by_lens;
          let val = byLens ? (state.lens in byLens ? byLens[state.lens] : byLens.game) : null;
          if (val === undefined) val = null;
          if (val !== null) {
            const pct = Math.round(val * 100);
            missHtml = `<span class="pv-miss" title="MISS AFTER ${escapeHtml(ln.san)}: ${pct}%">${pct}%</span>`;
          } else {
            missHtml = `<span class="pv-miss pv-miss-pending" title="MISS AFTER ${escapeHtml(ln.san)}: ${isStreamingMiss ? "computing…" : "—"}">${isStreamingMiss ? '<span class="miss-spinner" aria-label="Computing"></span>' : "—"}</span>`;
          }
        }
        return `
          <div class="pv-line-row" data-pv-uci="${escapeHtml(ln.uci)}" title="Click to play ${escapeHtml(ln.san)} on the board">
            ${evalHtml}${missHtml}<span class="pv-moves">${escapeHtml(ln.pv_san || ln.san)}</span>
          </div>
        `;
      })
      .join("");

    box.querySelectorAll(".pv-line-row").forEach((row) => {
      row.addEventListener("click", () => {
        const uci = row.dataset.pvUci;
        if (!uci || uci.length < 4) return;
        commitUserMove(uci.slice(0, 2), uci.slice(2, 4), uci.length === 5 ? uci[4] : undefined);
      });
    });

    const listEl = document.getElementById("movesList");
    if (listEl) scrollActiveMove(listEl, state.variation ? state.variation.idx : state.plyIdx);
  }

  function renderBars(ctx) {
    const meta = state.game ? state.game.meta : { white: "White", black: "Black", white_elo: "", black_elo: "", result: "*" };
    const topIsBlack = !state.flipped;
    const isScratch = Boolean(state.game && state.game.is_scratch);

    const showPlayerElos = gameHasElo(state.game);

    document.getElementById("topName").textContent = topIsBlack ? meta.black : meta.white;
    document.getElementById("topElo").textContent = showPlayerElos && (topIsBlack ? meta.black_elo : meta.white_elo)
      ? `(${topIsBlack ? meta.black_elo : meta.white_elo})`
      : "";
    document.getElementById("botName").textContent = topIsBlack ? meta.white : meta.black;
    document.getElementById("botElo").textContent = showPlayerElos && (topIsBlack ? meta.white_elo : meta.black_elo)
      ? `(${topIsBlack ? meta.white_elo : meta.black_elo})`
      : "";

    // Digital clocks (hide clocks during variation or scratch)
    const topClkEl = document.getElementById("topClock");
    const botClkEl = document.getElementById("botClock");
    if (!state.variation && !isScratch && state.game) {
      const clks = clocksAtPly(state.plyIdx);
      const topClkStr = formatClock(topIsBlack ? clks.b : clks.w);
      const botClkStr = formatClock(topIsBlack ? clks.w : clks.b);
      if (topClkStr) { topClkEl.textContent = topClkStr; topClkEl.classList.remove("hidden"); }
      else { topClkEl.classList.add("hidden"); }
      if (botClkStr) { botClkEl.textContent = botClkStr; botClkEl.classList.remove("hidden"); }
      else { botClkEl.classList.add("hidden"); }
    } else {
      topClkEl.classList.add("hidden");
      botClkEl.classList.add("hidden");
    }

    const topFill = document.getElementById("topMissFill");
    const botFill = document.getElementById("botMissFill");
    const topNum = document.getElementById("topMissNum");
    const botNum = document.getElementById("botMissNum");
    const setMissFill = (activeSide, pct) => {
      const h = pct === null || pct === undefined || pct <= 0 ? "0%" : `${Math.max(2.5, pct)}%`;
      if (activeSide === "top") {
        botFill.classList.add("p-fill-snap");
        botFill.style.height = "0%";
        topFill.classList.remove("p-fill-snap");
        topFill.style.height = h;
        topFill.style.backgroundColor = MISS_BAR_COLOR;
      } else if (activeSide === "bot") {
        topFill.classList.add("p-fill-snap");
        topFill.style.height = "0%";
        botFill.classList.remove("p-fill-snap");
        botFill.style.height = h;
        botFill.style.backgroundColor = MISS_BAR_COLOR;
      } else {
        topFill.classList.add("p-fill-snap");
        botFill.classList.add("p-fill-snap");
        topFill.style.height = "0%";
        botFill.style.height = "0%";
      }
    };
    const clearMissDashTip = () => {
      const w = document.getElementById("missBarWrap");
      if (w) {
        w.classList.remove("has-dash-tip", "dash-tip-top", "dash-tip-bot");
        w.removeAttribute("data-dash-tip");
      }
    };
    clearMissDashTip();

    // Terminal end (checkmate, stalemate, insufficient material, 50/75-move, 3/5-fold repetition)
    if (ctx.isTerminalEnd && ctx.lastPly) {
      const lastPly = ctx.lastPly;
      const isMateEnd = Boolean(
        ctx.terminalReason === "checkmate" ||
        lastPly.played_eval_str === "#" ||
        (lastPly.san && lastPly.san.endsWith("#"))
      );
      if (isMateEnd) {
        setEvalBar(lastPly.mover === "w" ? 100 : 0, "#");
      } else if (ctx.terminalReason) {
        setEvalBar(50, "0.00");
      } else if (lastPly.wp_mover !== null && lastPly.played_loss !== null) {
        const moverWasWhite = lastPly.mover === "w";
        const wpMoverAfter = Math.max(0, Math.min(100, lastPly.wp_mover - lastPly.played_loss));
        let wpWhiteAfter = moverWasWhite ? wpMoverAfter : 100 - wpMoverAfter;
        let evalText = lastPly.played_eval_str || lastPly.eval_str || "0.00";
        if (evalText === "#") wpWhiteAfter = moverWasWhite ? 100 : 0;
        else if (meta.result === "1-0" && evalText.startsWith("+M")) wpWhiteAfter = 100;
        else if (meta.result === "0-1" && evalText.startsWith("-M")) wpWhiteAfter = 0;
        setEvalBar(wpWhiteAfter, evalText);
      } else if (ctx.plyObj) {
        setEvalBar(ctx.plyObj.wp_white, ctx.plyObj.eval_str);
      } else if (state.livePreview) {
        setEvalBar(state.livePreview.wp_white, state.livePreview.eval_str);
      } else {
        setEvalBar(50, "0.00");
      }

      document.getElementById("topPlayerStrip").classList.remove("active-turn", "waiting-turn");
      document.getElementById("botPlayerStrip").classList.remove("active-turn", "waiting-turn");
      const termTurn = (ctx.fen.split(" ")[1] || "w");
      const termTopActive = termTurn === (topIsBlack ? "b" : "w");
      setMissFill(null, null);
      topNum.textContent = state.showMiss && termTopActive ? "—" : "";
      botNum.textContent = state.showMiss && !termTopActive ? "—" : "";
      topNum.style.color = "var(--muted)";
      botNum.style.color = "var(--muted)";
      const missWrap = document.getElementById("missBarWrap");
      if (missWrap) {
        if (state.showMiss) {
          const termTip = drawReasonMessage(ctx.terminalReason || (isMateEnd ? "checkmate" : "stalemate"));
          missWrap.classList.add("has-dash-tip", termTopActive ? "dash-tip-top" : "dash-tip-bot");
          missWrap.setAttribute("data-dash-tip", termTip);
          missWrap.removeAttribute("title");
        } else {
          missWrap.title = "Chance a human at the chosen Elo drops ≥10% win chance";
        }
      }
      return;
    }

    // Active turn detection directly from FEN
    const fenTurn = (ctx.fen.split(" ")[1] || "w");
    const topSide = topIsBlack ? "b" : "w";
    const topIsActive = fenTurn === topSide;

    document.getElementById("topPlayerStrip").classList.toggle("active-turn", topIsActive);
    document.getElementById("topPlayerStrip").classList.toggle("waiting-turn", !topIsActive);
    document.getElementById("botPlayerStrip").classList.toggle("active-turn", !topIsActive);
    document.getElementById("botPlayerStrip").classList.toggle("waiting-turn", topIsActive);

    const plyObj = ctx.plyObj;
    if (!plyObj || !plyObj.lenses) {
      // Stage 1 live computation in progress — stream BOTH EVAL and MISS bar live as depth rises
      if (state.livePreview) {
        setEvalBar(state.livePreview.wp_white, state.livePreview.eval_str);
      } else {
        setEvalBar(50, "…");
      }

      const prevMissMap = state.livePreview && state.livePreview.miss_by_lens;
      if (state.showMiss && prevMissMap) {
        const rawVal = state.lens in prevMissMap ? prevMissMap[state.lens] : prevMissMap.game;
        if (rawVal === null || rawVal === undefined) {
          setMissFill(null, null);
          topNum.textContent = topIsActive ? "—" : "";
          botNum.textContent = !topIsActive ? "—" : "";
          topNum.style.color = "var(--muted)";
          botNum.style.color = "var(--muted)";
        } else {
          const pct = Math.round(rawVal * 100);
          if (topIsActive) {
            setMissFill("top", pct);
            topNum.textContent = `${pct}%`;
            topNum.style.color = "#ffffff";
            botNum.textContent = "";
          } else {
            setMissFill("bot", pct);
            botNum.textContent = `${pct}%`;
            botNum.style.color = "#ffffff";
            topNum.textContent = "";
          }
        }
      } else {
        setMissFill(null, null);
        topNum.innerHTML = state.showMiss && topIsActive ? '<span class="miss-spinner miss-spinner-sm" aria-label="Computing"></span>' : "";
        botNum.innerHTML = state.showMiss && !topIsActive ? '<span class="miss-spinner miss-spinner-sm" aria-label="Computing"></span>' : "";
        topNum.style.color = "var(--muted)";
        botNum.style.color = "var(--muted)";
      }
      return;
    }

    const ld = plyObj.lenses[state.lens] || plyObj.lenses.game;
    const isLowData = Boolean(!ld || ld.low_data || ld.mover_blunder_chance === null || ld.mover_blunder_chance === undefined);
    const hasDrawReason = Boolean(plyObj.draw_reason);
    const allSafe = !isLowData && !hasDrawReason && isAllLegalSafe(plyObj, ld);
    const isNoMiss = !isLowData && (hasDrawReason || plyObj.wp_mover < 10.0 || plyObj.n_legal <= 1 || allSafe);
    const hideMissBar = !state.showMiss || isLowData || isNoMiss;
    const missPct = hideMissBar ? null : Math.round(ld.mover_blunder_chance * 100);

    const missWrap = document.getElementById("missBarWrap");
    if (missWrap) {
      if (isNoMiss && state.showMiss) {
        let dashReason;
        if (hasDrawReason) {
          dashReason = drawReasonMessage(plyObj.draw_reason);
        } else if (plyObj.n_legal === 0) {
          dashReason = plyObj.eval_str === "#" ? "Checkmate" : "Stalemate";
        } else if (plyObj.n_legal === 1) {
          dashReason = "Only one legal move";
        } else if (allSafe) {
          dashReason = "Every legal move holds";
        } else {
          dashReason = "Win chance is below 10% (−5.95) — a ≥10% drop isn't possible";
        }
        missWrap.classList.add("has-dash-tip", topIsActive ? "dash-tip-top" : "dash-tip-bot");
        missWrap.setAttribute("data-dash-tip", dashReason);
        missWrap.removeAttribute("title");
      } else {
        missWrap.title = "Chance a human at the chosen Elo drops ≥10% win chance";
      }
    }

    setEvalBar(plyObj.wp_white, plyObj.eval_str);

    if (!state.showMiss) {
      setMissFill(null, null);
      topNum.textContent = "";
      botNum.textContent = "";
    } else if (hideMissBar) {
      setMissFill(null, null);
      topNum.textContent = topIsActive ? "—" : "";
      botNum.textContent = !topIsActive ? "—" : "";
      topNum.style.color = "var(--muted)";
      botNum.style.color = "var(--muted)";
    } else if (topIsActive) {
      setMissFill("top", missPct);
      topNum.textContent = `${missPct}%`;
      topNum.style.color = "#ffffff";
      botNum.textContent = "";
    } else {
      setMissFill("bot", missPct);
      botNum.textContent = `${missPct}%`;
      botNum.style.color = "#ffffff";
      topNum.textContent = "";
    }
  }

  function renderCaption() {
    const strip = document.getElementById("captionStrip");
    const momentsRow = document.getElementById("keyMomentsRow");
    const titleEl = document.getElementById("showcaseNotesTitle");
    const txt = document.getElementById("captionText");
    if (!state.game || state.variation) {
      strip.classList.add("hidden");
      return;
    }
    const moments = Array.isArray(state.game.key_moments) ? state.game.key_moments : [];
    const sub = state.game.showcase_subtitle || "";
    if (!moments.length && !sub) {
      strip.classList.add("hidden");
      return;
    }
    strip.classList.remove("hidden");
    if (titleEl) {
      titleEl.textContent = state.game.showcase_title || "";
    }

    let activeMoment = null;
    if (moments.length > 0) {
      momentsRow.classList.remove("hidden");
      momentsRow.innerHTML = moments
        .map((m) => {
          const isActive = m.ply === state.plyIdx;
          if (isActive) activeMoment = m;
          return `<button class="moment-chip ${isActive ? "active" : ""}" data-ply="${m.ply}"><strong>${escapeHtml(m.move)}</strong> <span class="moment-tag">${escapeHtml(m.tag)}</span></button>`;
        })
        .join("");
      momentsRow.querySelectorAll(".moment-chip").forEach((btn) => {
        btn.addEventListener("click", () => goToPly(Number(btn.dataset.ply)));
      });
    } else {
      momentsRow.classList.add("hidden");
      momentsRow.innerHTML = "";
    }
    txt.textContent = activeMoment && activeMoment.note ? activeMoment.note : sub;
  }

  function renderMoveList() {
    const varBar = document.getElementById("variationBar");
    const listEl = document.getElementById("movesList");

    if (state.variation) {
      const v = state.variation;
      varBar.classList.remove("hidden");
      document.getElementById("variationLabel").textContent = `Variation from ${v.branchLabel}`;
      listEl.innerHTML = buildMovePairsHtml(v.plies, v.idx, true);
      listEl.querySelectorAll("[data-vidx]").forEach((el) => {
        el.addEventListener("click", () => {
          cancelActiveLiveWork();
          state.selectedSq = null;
          v.idx = Number(el.dataset.vidx);
          renderAll();
          scheduleLiveAnalysis();
        });
      });
      scrollActiveMove(listEl, v.idx);
      return;
    }

    varBar.classList.add("hidden");
    const plies = state.game.plies;
    if (state.game.is_scratch && plies.length === 0) {
      listEl.innerHTML = `
        <div class="empty-moves">
          <div class="empty-moves-title">Position loaded</div>
          <div class="empty-moves-sub">Move pieces on the board or click a top line above to explore.</div>
        </div>
      `;
      return;
    }
    let html = buildMovePairsHtml(plies, state.plyIdx, false);
    if (state.game.meta.result && state.game.meta.result !== "*") {
      html += `<div class="game-result-row">${escapeHtml(state.game.meta.result)}</div>`;
    }
    listEl.innerHTML = html;
    listEl.querySelectorAll("[data-ply]").forEach((el) => {
      el.addEventListener("click", () => goToPly(Number(el.dataset.ply)));
    });
    scrollActiveMove(listEl, state.plyIdx);
  }

  function buildMovePairsHtml(plies, activePos, isVar) {
    let html = "";
    let i = 0;
    while (i < plies.length) {
      const p = plies[i];
      if (p.mover === "b") {
        html += `<div class="move-pair"><div class="move-num">${p.move_num}.</div><div class="move-cell" style="color:var(--muted);cursor:default;">…</div>${moveCellHtml(p, i + 1, activePos, isVar)}</div>`;
        i += 1;
      } else {
        const b = i + 1 < plies.length && plies[i + 1].mover === "b" ? plies[i + 1] : null;
        html += `<div class="move-pair"><div class="move-num">${p.move_num}.</div>${moveCellHtml(p, i + 1, activePos, isVar)}${b ? moveCellHtml(b, i + 2, activePos, isVar) : "<div></div>"}</div>`;
        i += b ? 2 : 1;
      }
    }
    return html;
  }

  function moveCellHtml(p, posAfter, activePos, isVar) {
    const attr = isVar ? `data-vidx="${posAfter}"` : `data-ply="${posAfter}"`;
    return `
      <div class="move-cell ${posAfter === activePos ? "active" : ""}" ${attr}>
        <span>${escapeHtml(p.san)}</span>
      </div>
    `;
  }

  function scrollActiveMove(listEl, pos) {
    const activeEl = listEl.querySelector(".active");
    if (activeEl) {
      const cRect = listEl.getBoundingClientRect();
      const eRect = activeEl.getBoundingClientRect();
      if (eRect.top < cRect.top) listEl.scrollTop -= cRect.top - eRect.top;
      else if (eRect.bottom > cRect.bottom) listEl.scrollTop += eRect.bottom - cRect.bottom;
    } else if (pos === 0) {
      listEl.scrollTop = 0;
    }
  }

  function needsDeepDiveMiss(plyObj) {
    if (!state.deepDive || !plyObj || plyObj.precomputed_miss_after || plyObj.draw_reason) return false;
    return !(plyObj._deepMissAfterLenses && plyObj._deepMissAfterLenses.has(state.lens));
  }

  function parseEvalForMover(evalStr, moverIsWhite, fallbackLoss = 0) {
    const s = String(evalStr || "").trim();
    if (s === "#") return 100000;
    const mateM = /^([+-])M(\d+)$/i.exec(s);
    if (mateM) {
      const sign = mateM[1] === "+" ? 1 : -1;
      const whiteScore = sign * (100000 - Number(mateM[2]));
      return moverIsWhite ? whiteScore : -whiteScore;
    }
    const num = Number(s);
    if (s !== "" && !Number.isNaN(num)) {
      const whiteScore = num * 100;
      return moverIsWhite ? whiteScore : -whiteScore;
    }
    return -(Number(fallbackLoss) || 0) * 100;
  }

  function sortCandidatesByEval(cands, moverIsWhite) {
    return cands.slice().sort((a, b) => {
      // Best move first from mover's POV (works for both White and Black)
      const ea = parseEvalForMover(a.eval, moverIsWhite, a.loss);
      const eb = parseEvalForMover(b.eval, moverIsWhite, b.loss);
      if (Math.abs(ea - eb) > 1e-6) return eb - ea;
      if (a.is_best !== b.is_best) return a.is_best ? -1 : 1;
      return b.prob - a.prob;
    });
  }

  function formatMissAfterCell(c, isStreamingMiss, doneUcis) {
    if (c.miss_after !== null && c.miss_after !== undefined) {
      const pct = Math.round(c.miss_after * 100);
      return `<td class="opp-miss-cell">${pct}%</td>`;
    }
    const alreadyDone = Boolean(doneUcis && doneUcis.has(c.uci));
    if (isStreamingMiss && !alreadyDone) {
      return `<td class="opp-miss-cell opp-miss-pending"><span class="miss-spinner" aria-label="Computing"></span></td>`;
    }
    return `<td class="opp-miss-cell opp-miss-pending" title="No ≥10% win drop possible for other player after this move">—</td>`;
  }

  function renderDeepDive(ctx) {
    if (!state.deepDive || !state.game) return;
    const plyObj = ctx.plyObj;
    const isEndState = Boolean(ctx.isTerminalEnd);
    const lastPly = ctx.lastPly;

    const tbody = document.getElementById("candBody");

    if (isEndState) {
      const endLead = ctx.terminalReason
        ? `${drawReasonMessage(ctx.terminalReason)}`
        : `Game ended (${state.game.meta.result})`;
      const afterMove = lastPly
        ? ` after ${lastPly.move_num}${lastPly.mover === "w" ? "." : "..."}${lastPly.san}`
        : "";
      tbody.innerHTML = `<tr><td colspan="6" style="color:var(--muted);text-align:center;padding:12px;">${escapeHtml(endLead)}${escapeHtml(afterMove)}. Step back (◀) to inspect pre-move lines.</td></tr>`;
    } else if (!plyObj || !plyObj.lenses) {
      tbody.innerHTML = `<tr><td colspan="6" style="color:var(--muted);text-align:center;padding:14px;"><span class="miss-spinner" aria-hidden="true"></span> Computing live lines &amp; MISS</td></tr>`;
    } else if (plyObj.draw_reason) {
      tbody.innerHTML = `<tr><td colspan="6" style="color:var(--muted);text-align:center;padding:12px;">${escapeHtml(drawReasonMessage(plyObj.draw_reason))}.</td></tr>`;
    } else {
      const ld = plyObj.lenses[state.lens] || plyObj.lenses.game;
      const isLowData = Boolean(!ld || ld.low_data || ld.mover_blunder_chance === null || ld.mover_blunder_chance === undefined);

      const moverIsWhite = (plyObj.mover || (ctx.fen.split(" ")[1] || "w")) === "w";
      const rawCands = isLowData ? [] : (ld.candidates || []);
      const cands = sortCandidatesByEval(rawCands, moverIsWhite);
      const isStreamingMiss = state.showMiss && state.evalLines > 0 && needsDeepDiveMiss(plyObj);
      const doneUcis = plyObj._missAfterDoneUcis || null;
      const playedUci = ctx.playedUci || null;

      tbody.innerHTML = cands.length
        ? cands
            .map((c) => {
              const pct = Math.round(c.prob * 100);
              const isPlayed = Boolean(playedUci && c.uci === playedUci);
              const isMiss = c.loss >= 10.0;
              const cls = isMiss ? "holds-miss" : "holds-no";
              const label = isMiss ? "MISS" : "No";
              return `
                <tr class="${isPlayed ? "cand-row-played" : ""} cand-row-clickable" data-cand-uci="${escapeHtml(c.uci)}" title="Click to play ${escapeHtml(c.san)} on the board">
                  <td><strong>${escapeHtml(c.san)}</strong> ${isPlayed ? '<span style="font-size:10.5px;color:var(--accent);">(played)</span>' : ""}</td>
                  <td class="prob-pct-cell">${pct}%</td>
                  <td><code>${escapeHtml(formatDisplayEval(c.eval) || "—")}</code></td>
                  ${formatMissAfterCell(c, isStreamingMiss, doneUcis)}
                  <td>−${c.loss.toFixed(1)}%</td>
                  <td class="${cls}">${label}</td>
                </tr>
              `;
            })
            .join("")
        : `<tr><td colspan="6" style="color:var(--muted);text-align:center;padding:12px;">No legal moves.</td></tr>`;

      tbody.querySelectorAll("tr[data-cand-uci]").forEach((row) => {
        row.addEventListener("click", () => {
          const uci = row.dataset.candUci;
          if (!uci || uci.length < 4) return;
          commitUserMove(uci.slice(0, 2), uci.slice(2, 4), uci.length === 5 ? uci[4] : undefined);
        });
      });
    }

    renderTimelineAndSummary();
  }

  function getTimelinePointData(idx) {
    const plies = state.game ? state.game.plies : [];
    const n = plies.length;
    if (!n) return null;
    const clamped = Math.max(0, Math.min(n, idx));
    let moveLabel = "Start";
    if (clamped > 0) {
      const prev = plies[clamped - 1];
      moveLabel = `${prev.move_num}${prev.mover === "w" ? "." : "..."} ${prev.san}`;
    }

    let obj = null;
    if (clamped < n) {
      obj = plies[clamped];
    } else {
      obj =
        (state.game.end_position && state.game.end_position.lenses ? state.game.end_position : null) ||
        (state.game._tipPositions && state.game._tipPositions[n] && state.game._tipPositions[n].lenses
          ? state.game._tipPositions[n]
          : null);
    }

    let evalStr = "—";
    let missStr = "—";
    if (obj && obj.eval_str) {
      evalStr = formatDisplayEval(obj.eval_str);
      const ld = obj.lenses ? (obj.lenses[state.lens] || obj.lenses.game) : null;
      if (isValidMissPly(obj, ld)) missStr = `${Math.round(ld.mover_blunder_chance * 100)}%`;
    } else if (clamped === n && plies[n - 1] && plies[n - 1].played_eval_str) {
      evalStr = formatDisplayEval(plies[n - 1].played_eval_str);
    }

    return { idx: clamped, moveLabel, evalStr, missStr };
  }

  function renderTimelineAndSummary() {
    const canvas = document.getElementById("timelineCanvas");
    const ctx2d = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const midY = H / 2;
    ctx2d.clearRect(0, 0, W, H);

    const plies = state.game ? state.game.plies : [];
    const n = plies.length;
    const analyzedCount = plies.filter((p) => p.lenses && p.wp_white !== null).length;
    const fg = syncFullGameBanners();

    const timeSub = document.getElementById("timelineSub");
    if (timeSub) timeSub.textContent = "Shaded bands = ≥20% MISS";

    const step = W / Math.max(1, n);

    // Build continuous segments across evaluated positions (ply 0 at x=0 .. final position n at x=W)
    const pts = [];
    if (n > 0) {
      const wpToY = (wp) => H - (wp / 100) * (H - 12) - 6;
      for (let i = 0; i < n; i++) {
        if (plies[i].wp_white !== null && plies[i].wp_white !== undefined) {
          pts.push({
            idx: i,
            x: (i / n) * W,
            y: wpToY(plies[i].wp_white),
          });
        }
      }
      // Include the final position (ply n, after last move) at x=W so the chart runs edge-to-edge
      let endWpWhite = null;
      const endPos =
        (state.game && state.game.end_position && state.game.end_position.wp_white !== undefined && state.game.end_position.wp_white !== null
          ? state.game.end_position
          : null) ||
        (state.game && state.game._tipPositions && state.game._tipPositions[n] && state.game._tipPositions[n].wp_white !== undefined && state.game._tipPositions[n].wp_white !== null
          ? state.game._tipPositions[n]
          : null);
      if (endPos) {
        endWpWhite = endPos.wp_white;
      } else {
        const lastPly = plies[n - 1];
        if (lastPly && lastPly.wp_mover !== null && lastPly.played_loss !== null) {
          const moverWasWhite = lastPly.mover === "w";
          if (lastPly.played_eval_str === "#") {
            endWpWhite = moverWasWhite ? 100 : 0;
          } else {
            const wpMoverAfter = Math.max(0, Math.min(100, lastPly.wp_mover - lastPly.played_loss));
            endWpWhite = moverWasWhite ? wpMoverAfter : 100 - wpMoverAfter;
          }
        }
      }
      if (endWpWhite !== null && endWpWhite !== undefined) {
        pts.push({
          idx: n,
          x: W,
          y: wpToY(endWpWhite),
        });
      }
    }

    // 1) Draw Eval area fills first so they never slice/break the vertical MISS bands
    if (pts.length >= 2) {
      ctx2d.save();
      ctx2d.beginPath();
      ctx2d.rect(0, 0, W, midY);
      ctx2d.clip();
      ctx2d.beginPath();
      ctx2d.moveTo(pts[0].x, midY);
      pts.forEach((pt) => ctx2d.lineTo(pt.x, pt.y));
      ctx2d.lineTo(pts[pts.length - 1].x, midY);
      ctx2d.closePath();
      ctx2d.fillStyle = "rgba(255, 255, 255, 0.22)";
      ctx2d.fill();
      ctx2d.restore();

      ctx2d.save();
      ctx2d.beginPath();
      ctx2d.rect(0, midY, W, midY);
      ctx2d.clip();
      ctx2d.beginPath();
      ctx2d.moveTo(pts[0].x, midY);
      pts.forEach((pt) => ctx2d.lineTo(pt.x, pt.y));
      ctx2d.lineTo(pts[pts.length - 1].x, midY);
      ctx2d.closePath();
      ctx2d.fillStyle = "rgba(15, 14, 12, 0.45)";
      ctx2d.fill();
      ctx2d.restore();
    }

    // 2) Shaded MISS bands span full height continuously over the background fills
    for (let i = 0; i < n; i++) {
      const p = plies[i];
      const ldi = p.lenses ? (p.lenses[state.lens] || p.lenses.game) : null;
      if (!isValidMissPly(p, ldi)) continue;
      const mp = Math.round(ldi.mover_blunder_chance * 100);
      if (mp >= TOUGH_MISS_THRESHOLD) {
        const alpha = Math.min(0.36, (mp / 100) * 0.40);
        ctx2d.fillStyle = `rgba(111, 130, 150, ${alpha})`;
        ctx2d.fillRect(i * step, 0, Math.max(2, step + 0.5), H);
      }
    }

    // 3) Center zero line and crisp Eval curve on top
    ctx2d.strokeStyle = "rgba(255, 255, 255, 0.16)";
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    ctx2d.moveTo(0, midY);
    ctx2d.lineTo(W, midY);
    ctx2d.stroke();

    if (pts.length >= 2) {
      ctx2d.beginPath();
      pts.forEach((pt, k) => (k === 0 ? ctx2d.moveTo(pt.x, pt.y) : ctx2d.lineTo(pt.x, pt.y)));
      ctx2d.strokeStyle = "#d8d6d2";
      ctx2d.lineWidth = 1.75;
      ctx2d.stroke();
    } else if (pts.length === 1) {
      ctx2d.fillStyle = "#d8d6d2";
      ctx2d.beginPath();
      ctx2d.arc(pts[0].x, pts[0].y, 3, 0, Math.PI * 2);
      ctx2d.fill();
    }

    // Subtle hover hairline when inspecting timeline
    if (n > 0 && state.timelineHoverIdx !== null && state.timelineHoverIdx !== state.plyIdx) {
      const hx = Math.max(1, Math.min(W - 1, (state.timelineHoverIdx / n) * W));
      ctx2d.strokeStyle = "rgba(255, 255, 255, 0.28)";
      ctx2d.lineWidth = 1;
      ctx2d.beginPath();
      ctx2d.moveTo(hx, 0);
      ctx2d.lineTo(hx, H);
      ctx2d.stroke();
    }

    // Playhead cursor (aligned to position index 0..n)
    if (n > 0) {
      const cx = Math.max(1, Math.min(W - 1, (state.plyIdx / n) * W));
      ctx2d.strokeStyle = "#3692e7";
      ctx2d.lineWidth = 2;
      ctx2d.beginPath();
      ctx2d.moveTo(cx, 0);
      ctx2d.lineTo(cx, H);
      ctx2d.stroke();
    }

    // Game Summary table — only display numbers once every ply of the game is evaluated
    const summaryEl = document.getElementById("summaryTable");
    const allPliesEvaluated = n > 0 && analyzedCount === n;
    const sum = allPliesEvaluated ? computeGameSummary(plies, state.lens) : null;
    const hasSummary = Boolean(
      sum && ((sum.w && sum.w.raw_accuracy !== undefined) || (sum.b && sum.b.raw_accuracy !== undefined))
    );

    if (!hasSummary) {
      let emptyHtml;
      if (state.game && state.game.is_scratch) {
        emptyHtml = n === 0
          ? "Play moves on the board to compute accuracy &amp; MISS summary."
          : `<span class="miss-spinner miss-spinner-sm" aria-hidden="true"></span> Calculating summary (${analyzedCount}/${n} positions)…`;
      } else if (fg.status === "running") {
        emptyHtml = "Waiting for full-game analysis to finish…";
      } else if (fg.status === "paused") {
        emptyHtml = "Resume full-game analysis above to see accuracy &amp; MISS summary.";
      } else {
        emptyHtml = "Run full-game analysis above to see accuracy &amp; MISS summary.";
      }
      summaryEl.innerHTML = `
        <tbody>
          <tr><td colspan="3" class="summary-empty-cell">
            ${emptyHtml}
          </td></tr>
        </tbody>
      `;
      return;
    }

    const ws = sum.w || {};
    const bs = sum.b || {};
    const fmtPct = (v) => (v === null || v === undefined ? `<span class="sum-dim">—</span>` : `<strong>${v.toFixed(1)}%</strong>`);
    const fmtMissPair = (s) => {
      if (!s || !s.validCount) return `<span class="sum-dim">—</span>`;
      return `<strong>${s.actualMisses}</strong> <span class="sum-dim">/ ${s.expectedMisses.toFixed(1)}</span>`;
    };
    const fmtTough = (s) => {
      if (!s || !s.toughFaced) return `<span class="sum-dim">—</span>`;
      return `${s.toughSolved}/${s.toughFaced}`;
    };
    const fmtPosed = (s) => {
      if (!s || !s.count) return `<span class="sum-dim">—</span>`;
      return `${s.testsPosed}`;
    };
    const fmtMoveJump = (m) => {
      if (!m) return `<span class="sum-dim">—</span>`;
      const numLabel = `${m.moveNum}${m.mover === "w" ? "." : "..."}${m.san}`;
      return `<button class="sum-move-link" type="button" data-ply="${m.ply}">${escapeHtml(numLabel)} <span class="sum-move-meta">(${m.missPct}%)</span></button>`;
    };

    const formatSummaryPlayer = (rawName, fallback) => {
      const full = String(rawName || "").trim();
      if (!full || full === "?" || /^anonymous$/i.test(full) || full.toLowerCase() === fallback.toLowerCase()) {
        return { display: fallback, full: fallback };
      }
      const commaIdx = full.indexOf(",");
      const display = commaIdx > 0 ? full.slice(0, commaIdx).trim() : full;
      return { display: display || full, full };
    };
    const isGameEloLens = state.lens === "game" && gameHasElo(state.game);
    const activeLensLabel = state.lens === "2400" ? "2400+" : state.lens;
    const meta = (state.game && state.game.meta) || {};
    const wPlayer = formatSummaryPlayer(meta.white, "White");
    const bPlayer = formatSummaryPlayer(meta.black, "Black");
    const wHdrElo = isGameEloLens ? String(meta.white_elo) : `at ${activeLensLabel}`;
    const bHdrElo = isGameEloLens ? String(meta.black_elo) : `at ${activeLensLabel}`;
    const renderPlayerTh = (side, player, eloText) => {
      const colorWord = side === "w" ? "White" : "Black";
      return `
        <th class="sum-player-th">
          <div class="sum-player-head">
            <span class="sum-player-name-row">
              <span class="sum-color-pip pip-${side}" aria-label="${colorWord}"></span>
              <span class="sum-player-name">${escapeHtml(player.display)}</span>
            </span>
            <span class="sum-player-elo">${escapeHtml(eloText)}</span>
          </div>
        </th>`;
    };
    summaryEl.innerHTML = `
      <thead>
        <tr>
          <th>Metric</th>
          ${renderPlayerTh("w", wPlayer, wHdrElo)}
          ${renderPlayerTh("b", bPlayer, bHdrElo)}
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><span class="inline-tip tip-left" tabindex="0" data-tip="Average move accuracy (0–100%) based on Win % lost per move">Engine Accuracy</span></td>
          <td>${fmtPct(ws.raw_accuracy)}</td>
          <td>${fmtPct(bs.raw_accuracy)}</td>
        </tr>
        <tr>
          <td><span class="inline-tip tip-left" tabindex="0" data-tip="Actual moves dropping ≥10% win chance vs. expected at this Elo">MISSes (Actual / Exp.)</span></td>
          <td>${fmtMissPair(ws)}</td>
          <td>${fmtMissPair(bs)}</td>
        </tr>
        <tr>
          <td><span class="inline-tip tip-left" tabindex="0" data-tip="Positions with ≥20% MISS where the player held (&lt;10% win drop)">Tough Moves Solved (≥20%)</span></td>
          <td>${fmtTough(ws)}</td>
          <td>${fmtTough(bs)}</td>
        </tr>
        <tr>
          <td><span class="inline-tip tip-left" tabindex="0" data-tip="Sound moves (&lt;10% drop) that left the other player facing ≥20% MISS">Tests Posed (≥20%)</span></td>
          <td>${fmtPosed(ws)}</td>
          <td>${fmtPosed(bs)}</td>
        </tr>
        <tr>
          <td><span class="inline-tip tip-left" tabindex="0" data-tip="Highest-MISS position solved (&lt;10% win drop) — click to jump">Hardest Move Found</span></td>
          <td>${fmtMoveJump(ws.hardestFound, false)}</td>
          <td>${fmtMoveJump(bs.hardestFound, false)}</td>
        </tr>
        <tr>
          <td><span class="inline-tip tip-left" tabindex="0" data-tip="Largest win-% drop (≥10%), with its pre-move MISS % — click to jump">Biggest Miss</span></td>
          <td>${fmtMoveJump(ws.biggestMiss, true)}</td>
          <td>${fmtMoveJump(bs.biggestMiss, true)}</td>
        </tr>
      </tbody>
    `;
    summaryEl.querySelectorAll(".sum-move-link[data-ply]").forEach((btn) => {
      btn.addEventListener("click", () => goToPly(Number(btn.dataset.ply)));
    });
  }

  function isValidMissPly(plyObj, ld) {
    if (!plyObj || !ld || ld.low_data || plyObj.draw_reason) return false;
    if (plyObj.wp_mover === null || plyObj.wp_mover === undefined || plyObj.wp_mover < 10.0) return false;
    if (plyObj.n_legal !== null && plyObj.n_legal !== undefined && plyObj.n_legal <= 1) return false;
    if (isAllLegalSafe(plyObj, ld)) return false;
    return ld.mover_blunder_chance !== null && ld.mover_blunder_chance !== undefined;
  }

  function computeGameSummary(plies, lensKey) {
    const out = { w: {}, b: {} };
    for (const side of ["w", "b"]) {
      const sp = plies.filter((p) => p.mover === side && p.lenses && p.played_loss !== null && p.played_loss !== undefined);
      if (!sp.length) continue;

      let accSum = 0;
      let validCount = 0;
      let actualMisses = 0;
      let expectedMissSum = 0;
      let toughFaced = 0;
      let toughSolved = 0;
      let testsPosed = 0;
      let hardestFound = null;
      let biggestMiss = null;

      for (const p of sp) {
        const loss = Number(p.played_loss) || 0;
        const acc = p.move_accuracy ?? moveAccuracyLichess(loss);
        accSum += Math.max(0, Math.min(100, acc));

        const ld = p.lenses[lensKey] || p.lenses.game;
        if (isValidMissPly(p, ld)) {
          validCount += 1;
          const bc = ld.mover_blunder_chance;
          const mp = Math.round(bc * 100);
          const isMiss = loss >= 10.0;
          expectedMissSum += bc;

          if (isMiss) {
            actualMisses += 1;
            if (
              !biggestMiss ||
              loss > biggestMiss.loss ||
              (loss === biggestMiss.loss && bc > biggestMiss._bc)
            ) {
              biggestMiss = {
                ply: p.ply,
                moveNum: p.move_num,
                san: p.san,
                mover: p.mover,
                missPct: mp,
                loss,
                _bc: bc,
              };
            }
          } else {
            const pBest = ld.maia_p_best !== null && ld.maia_p_best !== undefined ? ld.maia_p_best : 1;
            if (
              !hardestFound ||
              bc > hardestFound._bc ||
              (bc === hardestFound._bc && loss < hardestFound.loss) ||
              (bc === hardestFound._bc && loss === hardestFound.loss && pBest < hardestFound._pBest)
            ) {
              hardestFound = {
                ply: p.ply,
                moveNum: p.move_num,
                san: p.san,
                mover: p.mover,
                missPct: mp,
                loss,
                _bc: bc,
                _pBest: pBest,
              };
            }
          }

          if (mp >= TOUGH_MISS_THRESHOLD) {
            toughFaced += 1;
            if (!isMiss) toughSolved += 1;
          }
        }

        // Sound (non-MISS) move that leaves opponent facing a ≥20% MISS position
        if (loss < 10.0 && p.ply + 1 < plies.length) {
          const nxt = plies[p.ply + 1];
          const nld = nxt && nxt.lenses ? (nxt.lenses[lensKey] || nxt.lenses.game) : null;
          if (isValidMissPly(nxt, nld) && Math.round(nld.mover_blunder_chance * 100) >= TOUGH_MISS_THRESHOLD) {
            testsPosed += 1;
          }
        }
      }

      out[side] = {
        count: sp.length,
        raw_accuracy: Math.round((accSum / sp.length) * 10) / 10,
        validCount,
        actualMisses,
        expectedMisses: Math.round(expectedMissSum * 10) / 10,
        toughFaced,
        toughSolved,
        testsPosed,
        hardestFound,
        biggestMiss,
      };
    }
    return out;
  }

  function setDeepDive(open) {
    state.deepDive = Boolean(open);
    const ddStack = document.getElementById("deepDiveStack");
    const ddBtn = document.getElementById("toggleDeepDiveBtn");
    if (ddStack) ddStack.classList.toggle("hidden", !state.deepDive);
    if (ddBtn) {
      ddBtn.textContent = state.deepDive ? "Hide Deep-Dive ▴" : "Show Deep-Dive ▾";
      ddBtn.setAttribute("aria-expanded", String(state.deepDive));
    }
  }

  function renderEmptyState() {
    const topIsBlack = !state.flipped;
    renderBoard(START_FEN, null);
    setEvalBar(50, "0.00");

    document.getElementById("topName").textContent = topIsBlack ? "Black" : "White";
    document.getElementById("topElo").textContent = "";
    document.getElementById("botName").textContent = topIsBlack ? "White" : "Black";
    document.getElementById("botElo").textContent = "";
    document.getElementById("topClock").classList.add("hidden");
    document.getElementById("botClock").classList.add("hidden");
    document.getElementById("topPlayerStrip").classList.remove("active-turn", "waiting-turn");
    document.getElementById("botPlayerStrip").classList.remove("active-turn", "waiting-turn");

    const topFill = document.getElementById("topMissFill");
    const botFill = document.getElementById("botMissFill");
    const topNum = document.getElementById("topMissNum");
    const botNum = document.getElementById("botMissNum");
    const clearMissDashTip = () => {
      const w = document.getElementById("missBarWrap");
      if (w) {
        w.classList.remove("has-dash-tip", "dash-tip-top", "dash-tip-bot");
        w.removeAttribute("data-dash-tip");
      }
    };
    clearMissDashTip();
    topFill.classList.add("p-fill-snap");
    botFill.classList.add("p-fill-snap");
    topFill.style.height = "0%";
    botFill.style.height = "0%";
    topNum.textContent = "";
    botNum.textContent = "";

    syncEngineHeaderLines(null);

    const pvBox = document.getElementById("engineLinesBox");
    if (pvBox) { pvBox.classList.add("hidden"); pvBox.innerHTML = ""; }
    syncFullGameBanners();
    document.getElementById("variationBar").classList.add("hidden");
    document.getElementById("captionStrip").classList.add("hidden");
    setDeepDive(false);
    const ddBtn = document.getElementById("toggleDeepDiveBtn");
    ddBtn.disabled = true;

    const listEl = document.getElementById("movesList");
    listEl.innerHTML = `
      <div class="empty-moves">
        <div class="empty-moves-title">No game loaded</div>
        <div class="empty-moves-sub">Load a showcase game, analyze your own game, or move pieces directly on the board.</div>
        <div class="empty-moves-actions">
          <button class="ctrl-btn" id="emptyLoadShowcaseBtn" type="button">Load Showcase Game</button>
          <button class="btn-primary" id="emptyAnalyzeGameBtn" type="button">Analyze Your Game</button>
        </div>
      </div>
    `;
    const emptyShowcaseBtn = document.getElementById("emptyLoadShowcaseBtn");
    if (emptyShowcaseBtn) {
      emptyShowcaseBtn.addEventListener("click", () => {
        setTopDrawer("showcaseDrawer", true);
      });
    }
    const emptyAnalyzeBtn = document.getElementById("emptyAnalyzeGameBtn");
    if (emptyAnalyzeBtn) {
      emptyAnalyzeBtn.addEventListener("click", () => {
        setTopDrawer("importDrawer", true);
      });
    }
  }

  function renderAll() {
    if (!state.game) {
      renderEmptyState();
      syncUrlState();
      return;
    }

    const ddBtn = document.getElementById("toggleDeepDiveBtn");
    ddBtn.disabled = false;

    const ctx = getActiveContext();
    syncEngineHeaderLines(ctx);
    syncFullGameBanners();
    renderBoard(ctx.fen, ctx.lastMoveUci);
    renderBars(ctx);
    renderEngineLines(ctx);
    renderCaption();
    renderMoveList();
    renderDeepDive(ctx);
    syncUrlState();
  }

  // -------------------------------------------------------------------------
  // Live Two-Stage Engine Scheduler (Stage 1 Position + Stage 2 Opp MISS)
  // -------------------------------------------------------------------------

  function cancelActiveLiveWork() {
    const eng = getEngine();
    if (eng && typeof eng.cancelCalibration === "function") eng.cancelCalibration();
    state.liveRunSeq += 1;
    state.livePreview = null;
    state.liveBusyMsg = "";
    state.missBusyMsg = "";
    if (state.liveAbortCtrl) {
      state.liveAbortCtrl.abort();
      state.liveAbortCtrl = null;
    }
  }

  function getFullGameBannerState() {
    const isLivePgn = Boolean(state.game && state.game.is_live && !state.game.is_scratch);
    const plies = isLivePgn && Array.isArray(state.game.plies) ? state.game.plies : [];
    const total = plies.length;
    const done = total ? plies.filter((p) => p.lenses && p.wp_white !== null).length : 0;

    if (!isLivePgn || total === 0 || done >= total) {
      state.fullGamePaused = false;
      return {
        visible: false,
        showTopBar: false,
        showDeepBar: false,
        status: "complete",
        done,
        total,
        pct: 100,
        spinner: false,
        text: "",
        btnLabel: "",
      };
    }

    const pct = Math.max(0, Math.min(100, (done / total) * 100));
    if (state.fullGameRunning) {
      const eta = getFullGameEtaSuffix(done, total);
      const fgLabel = getSearchConfig(state.game.full_game_preset || state.fullGameSearchPreset).label;
      const suffix = eta || ` · ${fgLabel}`;
      return {
        visible: true,
        showTopBar: true,
        showDeepBar: true,
        status: "running",
        done,
        total,
        pct,
        spinner: true,
        text: `Full-game analysis · ${done}/${total}${suffix}`,
        btnLabel: "Stop",
      };
    }

    if (state.fullGamePaused) {
      return {
        visible: true,
        showTopBar: true,
        showDeepBar: true,
        status: "paused",
        done,
        total,
        pct,
        spinner: false,
        text: `Full-game analysis paused · ${done}/${total}`,
        btnLabel: "Resume",
      };
    }

    return {
      visible: true,
      showTopBar: false,
      showDeepBar: true,
      status: "idle",
      done,
      total,
      pct,
      spinner: false,
      text: `Full game · ${done}/${total} positions`,
      btnLabel: "Analyze Full Game",
    };
  }

  function applyFullGameBannerEl(el, spinnerEl, textEl, fillEl, btnEl, fg, show) {
    if (!el) return;
    if (!show) {
      el.classList.add("hidden");
      return;
    }
    el.dataset.state = fg.status;
    if (spinnerEl) spinnerEl.classList.toggle("hidden", !fg.spinner);
    if (textEl) textEl.textContent = fg.text;
    if (fillEl) fillEl.style.width = `${fg.pct}%`;
    if (btnEl && !btnEl.dataset.calibrating) {
      btnEl.textContent = fg.btnLabel;
    }
    el.classList.remove("hidden");
  }

  function syncFullGameBanners() {
    const fg = getFullGameBannerState();
    applyFullGameBannerEl(
      document.getElementById("fullGameBar"),
      document.getElementById("fullGameSpinner"),
      document.getElementById("fullGameProgressText"),
      document.getElementById("fullGameProgressFill"),
      document.getElementById("btnFullGameAction"),
      fg,
      fg.showTopBar
    );
    applyFullGameBannerEl(
      document.getElementById("deepDiveFullGameBar"),
      document.getElementById("deepFullGameSpinner"),
      document.getElementById("deepFullGameProgressText"),
      document.getElementById("deepFullGameProgressFill"),
      document.getElementById("btnDeepFullGameAction"),
      fg,
      fg.showDeepBar
    );
    return fg;
  }

  function stopFullGameAnalysis({ paused = false } = {}) {
    const wasRunning = state.fullGameRunning;
    if (state.fullGameAbortCtrl) {
      state.fullGameAbortCtrl.abort();
      state.fullGameAbortCtrl = null;
    }
    state.fullGameRunning = false;
    state.fullGameStartedAt = null;
    state.fullGameDoneAtStart = 0;
    if (paused && wasRunning && state.game && state.game.is_live && !state.game.is_scratch) {
      const plies = state.game.plies || [];
      const done = plies.filter((p) => p.lenses && p.wp_white !== null).length;
      state.fullGamePaused = done < plies.length;
    } else if (!paused) {
      state.fullGamePaused = false;
    }
    syncFullGameBanners();
  }

  async function scheduleLiveAnalysis() {
    const eng = getEngine();
    if (!eng || !state.game) return;

    const ctx = getActiveContext();
    markVisitedPly(state.game, state.plyIdx);
    const isFinishedEnd = Boolean(ctx.isTerminalEnd);

    const sc = getSearchConfig();
    const showAnyBar = state.showEval || state.showMiss;
    const isPrecomputedFull = Boolean(!ctx.isLiveSource && ctx.plyObj && ctx.plyObj.precomputed_miss_after);
    const isTerminalDraw = Boolean(ctx.plyObj && ctx.plyObj.draw_reason);
    const isFullGamePly = Boolean(ctx.isLiveSource && ctx.plyObj && ctx.plyObj._fromFullGame && !state.searchOverridden);
    const needsStage1 = !isFinishedEnd && (!ctx.plyObj || !ctx.plyObj.lenses || (!isFullGamePly && !isTerminalDraw && ctx.isLiveSource && ctx.plyObj._searchPreset && ctx.plyObj._searchPreset !== state.searchPreset));
    const needsTopLinesPv = !isFinishedEnd && !isTerminalDraw && !isPrecomputedFull && showAnyBar && state.evalLines > 0 && ctx.plyObj && (!Array.isArray(ctx.plyObj.top_lines) || ctx.plyObj.top_lines.length < Math.min(state.evalLines, ctx.plyObj.n_legal || 8));
    const wantsMissAfter = state.showMiss && state.evalLines > 0;
    const needsStage2 = !isFinishedEnd && !isTerminalDraw && !isPrecomputedFull && wantsMissAfter && (!ctx.plyObj || (ctx.plyObj._missAfterCount || 0) < state.evalLines || needsDeepDiveMiss(ctx.plyObj));
    const pendingBgPlies = getPendingTimelinePlies();
    if (!needsStage1 && !needsTopLinesPv && !needsStage2 && !pendingBgPlies.length) return;

    cancelActiveLiveWork();
    const runSeq = state.liveRunSeq;
    const ctrl = new AbortController();
    state.liveAbortCtrl = ctrl;

    try {
      let currentObj = ctx.plyObj;

      if (needsStage1) {
        state.liveBusyMsg = eng.status.sfReady && eng.status.maiaReady ? "thinking" : "loading engine";
        syncEngineHeaderLines(ctx);

        const res = await eng.analyzePosition({
          initialFen: ctx.initialFen,
          movesBefore: ctx.movesBefore,
          whiteElo: ctx.whiteElo,
          blackElo: ctx.blackElo,
          tc: ctx.tc,
          playedUci: ctx.playedUci || null,
          nodesMain: sc.nodesMain,
          nodesAux: sc.nodesAux,
          signal: ctrl.signal,
          onPreview: (pv) => {
            if (runSeq !== state.liveRunSeq || ctrl.signal.aborted) return;
            state.livePreview = pv;
            state.liveBusyMsg = `depth ${pv.depth}`;
            syncEngineHeaderLines(ctx);
            renderBars(ctx);
          },
        });
        if (!res || runSeq !== state.liveRunSeq || ctrl.signal.aborted) return;
        res._searchPreset = state.searchPreset;
        state.livePreview = null;
        state.liveBusyMsg = "";
        if (ctx.setSlot) ctx.setSlot(res);
        if (!state.variation && state.game && state.game.is_live) {
          if (state.plyIdx < state.game.plies.length) {
            linkAdjacentPlyOutcomes(state.game.plies, state.plyIdx);
          } else if (state.plyIdx === state.game.plies.length && state.game.plies.length > 0) {
            const last = state.game.plies[state.game.plies.length - 1];
            if (last.wp_mover !== null && res.wp_white !== null) {
              const lastMoverWpAfter = last.mover === "w" ? res.wp_white : 100.0 - res.wp_white;
              last.played_loss = Math.round(Math.max(0.0, last.wp_mover - lastMoverWpAfter) * 100) / 100;
              last.played_eval_str = res.eval_str;
              last.move_accuracy = Math.round(moveAccuracyLichess(last.played_loss) * 10) / 10;
              linkPlayedMissAfter(last, res);
            }
          }
        }
        currentObj = getActiveContext().plyObj || res;
        renderAll();
      } else if (needsTopLinesPv && currentObj && !ctrl.signal.aborted && runSeq === state.liveRunSeq) {
        // Enrich precomputed showcase positions with live MultiPV continuation strings (without touching cached EVAL/MISS!)
        state.liveBusyMsg = "lines";
        syncEngineHeaderLines(getActiveContext());
        const pvLines = await eng.fetchTopLines({
          initialFen: ctx.initialFen,
          movesBefore: ctx.movesBefore,
          multipv: Math.max(state.evalLines, 5),
          nodes: Math.min(sc.nodesMain, 120_000),
          signal: ctrl.signal,
        });
        if (pvLines && runSeq === state.liveRunSeq && !ctrl.signal.aborted) {
          // Preserve any previously computed miss_after_by_lens on matching moves
          const prevMap = new Map((currentObj.top_lines || []).map((x) => [x.uci, x.miss_after_by_lens]));
          for (const ln of pvLines) {
            if (prevMap.has(ln.uci)) ln.miss_after_by_lens = prevMap.get(ln.uci);
          }
          currentObj.top_lines = pvLines;
          renderEngineLines(getActiveContext());
        }
      }

      // Stage 2: Progressive MISS % streaming for top N lines (and all Deep-Dive candidates)
      if (
        !isFinishedEnd &&
        !isPrecomputedFull &&
        state.showMiss &&
        state.evalLines > 0 &&
        currentObj &&
        !currentObj.draw_reason &&
        ((currentObj._missAfterCount || 0) < state.evalLines || needsDeepDiveMiss(currentObj)) &&
        !ctrl.signal.aborted &&
        runSeq === state.liveRunSeq
      ) {
        state.liveBusyMsg = "";
        state.missBusyMsg = "MISS %";
        syncEngineHeaderLines(getActiveContext());

        await eng.streamMissAfter({
          initialFen: ctx.initialFen,
          movesBefore: ctx.movesBefore,
          whiteElo: ctx.whiteElo,
          blackElo: ctx.blackElo,
          tc: ctx.tc,
          parentResult: currentObj,
          activeLens: state.lens,
          maxLines: state.evalLines,
          includeDeepDiveCands: state.deepDive,
          nodesChildMain: sc.nodesChildMain,
          nodesChildAux: sc.nodesChildAux,
          signal: ctrl.signal,
          onCandidate: () => {
            if (runSeq !== state.liveRunSeq || ctrl.signal.aborted) return;
            const liveCtx = getActiveContext();
            renderEngineLines(liveCtx);
            if (state.deepDive) renderDeepDive(liveCtx);
          },
        });

        if (runSeq === state.liveRunSeq && !ctrl.signal.aborted) {
          state.missBusyMsg = "";
          const liveCtx = getActiveContext();
          syncEngineHeaderLines(liveCtx);
          renderEngineLines(liveCtx);
          if (state.deepDive) renderDeepDive(liveCtx);
        }
      } else if (runSeq === state.liveRunSeq && !ctrl.signal.aborted) {
        state.liveBusyMsg = "";
        state.missBusyMsg = "";
        syncEngineHeaderLines(getActiveContext());
      }

      // Quietly backfill any skipped visited / scratch plies behind the scenes so Timeline & Summary
      // are already ready if/when Deep-Dive is unfolded (cancelled instantly on any navigation).
      const bgPlies = getPendingTimelinePlies();
      if (bgPlies.length && !ctrl.signal.aborted && runSeq === state.liveRunSeq) {
        const targetGame = state.game;
        const plies = targetGame.plies;
        const meta = targetGame.meta;
        for (const i of bgPlies) {
          if (ctrl.signal.aborted || runSeq !== state.liveRunSeq || state.game !== targetGame) break;
          if (!plies[i] || plies[i].lenses) continue;
          const res = await eng.analyzePosition({
            initialFen: meta.initial_fen || START_FEN,
            movesBefore: plies.slice(0, i).map((p) => p.uci),
            whiteElo: meta.white_elo,
            blackElo: meta.black_elo,
            tc: meta.tc,
            playedUci: plies[i].uci,
            nodesMain: sc.nodesMain,
            nodesAux: sc.nodesAux,
            signal: ctrl.signal,
          });
          if (!res || ctrl.signal.aborted || runSeq !== state.liveRunSeq || state.game !== targetGame) break;
          mergeLiveResultIntoPly(plies[i], res);
          linkAdjacentPlyOutcomes(plies, i);
          syncFullGameBanners();
          if (state.deepDive) renderTimelineAndSummary();
        }
      }
    } catch (err) {
      if (runSeq === state.liveRunSeq && !ctrl.signal.aborted) {
        console.error("Live engine error:", err);
        state.liveBusyMsg = "";
        state.missBusyMsg = "";
        syncEngineHeaderLines(getActiveContext());
      }
    }
  }

  async function toggleFullGameAnalysis({ resuming = false } = {}) {
    const eng = getEngine();
    if (!eng || !state.game || !state.game.is_live) return;

    if (state.fullGameRunning) {
      stopFullGameAnalysis({ paused: true });
      renderAll();
      scheduleLiveAnalysis();
      return;
    }

    cancelActiveLiveWork();
    const ctrl = new AbortController();
    state.fullGameAbortCtrl = ctrl;
    state.fullGameRunning = true;
    state.fullGamePaused = false;
    const targetGame = state.game;
    const plies = targetGame.plies;
    const meta = targetGame.meta;
    const presetKey = (resuming && targetGame.full_game_preset)
      ? targetGame.full_game_preset
      : (state.fullGameSearchPreset || "balanced");
    const sc = getSearchConfig(presetKey);
    targetGame.full_game_preset = presetKey;
    state.fullGameSearchPreset = presetKey;
    state.searchPreset = presetKey;
    state.searchOverridden = false;
    state.liveOverrides = new Map();
    state.fullGameDoneAtStart = plies.filter((p) => p.lenses && p.wp_white !== null).length;
    state.fullGameStartedAt = performance.now();
    if (!resuming && !state.deepDive) {
      setDeepDive(true);
      renderDeepDive(getActiveContext());
    }
    syncFullGameBanners();
    syncEngineHeaderLines(getActiveContext());
    if (state.deepDive) renderTimelineAndSummary();

    try {
      for (let i = 0; i < plies.length; i++) {
        if (ctrl.signal.aborted || state.game !== targetGame) break;
        if (plies[i].lenses) continue;
        const movesBefore = plies.slice(0, i).map((p) => p.uci);
        const res = await eng.analyzePosition({
          initialFen: meta.initial_fen || START_FEN,
          movesBefore,
          whiteElo: meta.white_elo,
          blackElo: meta.black_elo,
          tc: meta.tc,
          playedUci: plies[i].uci,
          nodesMain: sc.nodesMain,
          nodesAux: sc.nodesAux,
          signal: ctrl.signal,
        });
        if (!res || ctrl.signal.aborted || state.game !== targetGame) break;
        mergeLiveResultIntoPly(plies[i], res, presetKey, true);
        // Link adjacent plies' played_loss & played MISS AFTER for exact step-forward continuity
        linkAdjacentPlyOutcomes(plies, i);
        syncFullGameBanners();
        if (state.deepDive) renderTimelineAndSummary();
        if ((i === state.plyIdx || i === state.plyIdx + 1) && !state.variation) renderAll();
      }
    } catch (err) {
      console.error("Full-game live analysis error:", err);
    } finally {
      const isCurrentRun = state.fullGameAbortCtrl === ctrl;
      const finishedNormally = !ctrl.signal.aborted && state.game === targetGame;
      if (isCurrentRun) {
        state.fullGameRunning = false;
        state.fullGameAbortCtrl = null;
        state.fullGameStartedAt = null;
        state.fullGameDoneAtStart = 0;
      }
      if (finishedNormally) {
        state.fullGamePaused = false;
      }
      syncFullGameBanners();
      if (state.game === targetGame && (isCurrentRun || finishedNormally)) {
        renderAll();
        if (finishedNormally && !state.variation) scheduleLiveAnalysis();
      }
    }
  }

  // -------------------------------------------------------------------------
  // Navigation & Game Loading
  // -------------------------------------------------------------------------

  function goToPly(idx) {
    if (!state.game) return;
    cancelActiveLiveWork();
    state.selectedSq = null;
    hidePromoPicker();
    if (state.variation) {
      state.variation = null;
    }
    state.plyIdx = Math.max(0, Math.min(state.game.plies.length, idx));
    renderAll();
    scheduleLiveAnalysis();
  }

  function stepBack() {
    if (!state.game) return;
    if (state.variation) {
      if (state.variation.idx > 1) {
        cancelActiveLiveWork();
        state.selectedSq = null;
        state.variation.idx -= 1;
        renderAll();
        scheduleLiveAnalysis();
      } else {
        exitVariation(state.variation.branchPly);
      }
      return;
    }
    goToPly(state.plyIdx - 1);
  }

  function stepForward() {
    if (!state.game) return;
    if (state.variation) {
      if (state.variation.idx < state.variation.plies.length) {
        cancelActiveLiveWork();
        state.selectedSq = null;
        state.variation.idx += 1;
        renderAll();
        scheduleLiveAnalysis();
      }
      return;
    }
    goToPly(state.plyIdx + 1);
  }

  function normalizeCachedMissContinuity(game) {
    if (!game || !Array.isArray(game.plies) || !game.plies.length) return;
    const plies = game.plies;
    const eng = getEngine();
    const initialFen = (game.meta && game.meta.initial_fen) || START_FEN;
    const allUcis = plies.map((p) => p.uci);

    const clearMoveMissAfter = (plyObj, uci, lkey) => {
      const ldata = plyObj.lenses && plyObj.lenses[lkey];
      if (ldata && Array.isArray(ldata.candidates)) {
        for (const c of ldata.candidates) {
          if (c.uci === uci) c.miss_after = null;
        }
      }
      if (Array.isArray(plyObj.top_lines)) {
        for (const ln of plyObj.top_lines) {
          if (ln.uci === uci && ln.miss_after_by_lens && lkey in ln.miss_after_by_lens) {
            ln.miss_after_by_lens[lkey] = null;
          }
        }
      }
    };

    // Keep step-forward continuity exact: if ply+1 has no valid MISS (e.g., all legal moves
    // hold with <10% win drop, ≤1 legal move, <10% win chance, or draw), scrub ply's played MISS AFTER.
    for (let i = 0; i < plies.length - 1; i++) {
      const cur = plies[i];
      const nxt = plies[i + 1];
      if (!cur || !cur.lenses || !cur.uci || !nxt || !nxt.lenses) continue;
      for (const lkey of Object.keys(cur.lenses)) {
        const nld = nxt.lenses[lkey] || nxt.lenses.game;
        if (!isValidMissPly(nxt, nld)) {
          clearMoveMissAfter(cur, cur.uci, lkey);
        }
      }
    }

    // Also scrub the final played move's cached MISS AFTER when the final board is a terminal draw/mate
    const last = plies[plies.length - 1];
    if (last && last.lenses && last.uci && eng && typeof eng.getTerminalDrawReason === "function") {
      if (eng.getTerminalDrawReason(initialFen, allUcis, false)) {
        for (const lkey of Object.keys(last.lenses)) {
          clearMoveMissAfter(last, last.uci, lkey);
        }
      }
    }
  }

  async function loadSample(sampleId, overridePly, preserveLens = false) {
    try {
      closeFullGameModal();
      setTopDrawer(null);
      stopFullGameAnalysis();
      cancelActiveLiveWork();
      state.variation = null;
      state.selectedSq = null;
      hidePromoPicker();

      const url = IS_STATIC
        ? `./samples/${encodeURIComponent(sampleId)}.json`
        : `/api/samples/${encodeURIComponent(sampleId)}`;
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      normalizeCachedMissContinuity(data);
      state.activeSampleId = sampleId;
      state.game = data;
      state.searchOverridden = false;
      state.liveOverrides = new Map();
      if (!preserveLens) {
        state.lens = gameHasElo(data) ? "game" : DEFAULT_BLANK_LENS;
      }
      state.flipped = Boolean(data.default_flipped);
      const targetPly = Number.isInteger(overridePly) ? overridePly : (data.highlight_ply || 0);
      state.plyIdx = Math.max(0, Math.min(data.plies.length, targetPly));
      document.querySelectorAll(".showcase-card").forEach((b) => {
        b.classList.toggle("active", b.dataset.id === sampleId);
      });
      setDeepDive(true);
      renderAll();
      scheduleLiveAnalysis();
    } catch (e) {
      console.error("Failed to load sample:", e);
    }
  }

  function isFullGameModalOpen() {
    const modal = document.getElementById("fullGameModal");
    return Boolean(modal && !modal.classList.contains("hidden"));
  }

  function closeFullGameModal() {
    const modal = document.getElementById("fullGameModal");
    if (modal) modal.classList.add("hidden");
    state.fullGameModalPending = null;
  }

  function updateFullGameModalPresetSelection(presetKey) {
    const key = FALLBACK_SEARCH_PRESETS[presetKey] ? presetKey : "balanced";
    const list = document.getElementById("fullGamePresetList");
    if (!list) return;
    list.querySelectorAll(".fg-preset-card").forEach((card) => {
      const isMatch = card.dataset.preset === key;
      card.classList.toggle("selected", isMatch);
      const radio = card.querySelector('input[type="radio"]');
      if (radio && radio.checked !== isMatch) radio.checked = isMatch;
    });
  }

  function populateFullGameModalElo(targetGame, defaultLens) {
    const sel = document.getElementById("fullGameModalEloSelect");
    if (!sel) return;
    const hasElo = gameHasElo(targetGame);
    const opts = [];
    if (hasElo) {
      opts.push({ value: "game", label: "Game Elo (default)" });
    }
    [
      ["600", "600 Elo"],
      ["900", "900 Elo"],
      ["1200", "1200 Elo"],
      ["1500", hasElo ? "1500 Elo" : "1500 Elo (default)"],
      ["1800", "1800 Elo"],
      ["2100", "2100 Elo"],
      ["2400", "2400+ Elo"],
    ].forEach(([value, label]) => opts.push({ value, label }));

    sel.innerHTML = opts
      .map((o) => `<option value="${escapeHtml(o.value)}">${escapeHtml(o.label)}</option>`)
      .join("");

    const validValues = new Set(opts.map((o) => o.value));
    const chosen = validValues.has(defaultLens)
      ? defaultLens
      : (hasElo ? "game" : DEFAULT_BLANK_LENS);
    sel.value = chosen;
  }

  function openFullGameModal(pending) {
    const modal = document.getElementById("fullGameModal");
    if (!modal || !pending) return;
    const targetGame = pending.mode === "import" ? pending.liveGame : state.game;
    if (!targetGame || !Array.isArray(targetGame.plies) || !targetGame.plies.length) return;

    const totalPlies = targetGame.plies.length;
    const remainingPlies = pending.mode === "import"
      ? totalPlies
      : targetGame.plies.filter((p) => !(p.lenses && p.wp_white !== null)).length;
    if (remainingPlies <= 0) return;

    const meta = targetGame.meta || {};
    const hasNamedPlayers =
      meta.white && meta.black && !(meta.white === "White" && meta.black === "Black");
    const matchupPrefix = hasNamedPlayers ? `${meta.white} vs. ${meta.black} · ` : "";
    const totalMoves = Math.ceil(totalPlies / 2);
    const donePlies = totalPlies - remainingPlies;
    const countLabel =
      pending.mode === "existing" && remainingPlies < totalPlies
        ? `${donePlies}/${totalPlies} evaluated · ${remainingPlies} remaining`
        : `${totalPlies} ${totalPlies === 1 ? "position" : "positions"} (${totalMoves} ${totalMoves === 1 ? "move" : "moves"})`;

    const subEl = document.getElementById("fullGameModalSub");
    if (subEl) subEl.textContent = `${matchupPrefix}${countLabel}`;

    ["fast", "balanced", "deep", "max"].forEach((key) => {
      const etaEl = modal.querySelector(`[data-eta-for="${key}"]`);
      if (etaEl) etaEl.textContent = estimateFullGameRange(key, remainingPlies);
    });

    const noteEl = document.getElementById("fullGameModalNote");
    if (noteEl) {
      noteEl.textContent = "You can review your game while the full-game analysis runs.";
    }

    const defaultLens =
      pending.mode === "import"
        ? (gameHasElo(targetGame) ? "game" : (state.lens === "game" ? DEFAULT_BLANK_LENS : state.lens))
        : state.lens;
    populateFullGameModalElo(targetGame, defaultLens);
    updateFullGameModalPresetSelection(state.fullGameSearchPreset || "balanced");

    state.fullGameModalPending = pending;
    modal.classList.remove("hidden");
    const confirmBtn = document.getElementById("confirmFullGameModalBtn");
    if (confirmBtn) {
      confirmBtn.textContent = pending.mode === "existing" && state.fullGamePaused ? "Resume Analysis" : "Start Analysis";
      confirmBtn.focus({ preventScroll: true });
    }
  }

  function confirmFullGameModal() {
    const pending = state.fullGameModalPending;
    if (!pending) {
      closeFullGameModal();
      return;
    }
    const checked = document.querySelector('#fullGamePresetList input[name="fullGamePreset"]:checked');
    const chosenPreset = checked && FALLBACK_SEARCH_PRESETS[checked.value] ? checked.value : "balanced";
    state.fullGameSearchPreset = chosenPreset;

    const eloSel = document.getElementById("fullGameModalEloSelect");
    const chosenLens = eloSel && VALID_LENSES.has(eloSel.value) ? eloSel.value : null;

    closeFullGameModal();

    if (pending.mode === "import" && pending.liveGame) {
      commitLoadedCustomGame(pending.liveGame, chosenLens, true);
    } else if (pending.mode === "existing" && state.game && state.game.is_live) {
      if (chosenLens && (chosenLens !== "game" || gameHasElo(state.game))) {
        state.lens = chosenLens;
        const mainEloSel = document.getElementById("eloSelect");
        if (mainEloSel && mainEloSel.value !== chosenLens) mainEloSel.value = chosenLens;
      }
      setDeepDive(true);
      renderAll();
      toggleFullGameAnalysis();
    }
  }

  function commitLoadedCustomGame(liveGame, overrideLens = null, autoAnalyzeFull = false) {
    stopFullGameAnalysis();
    cancelActiveLiveWork();
    state.variation = null;
    state.selectedSq = null;
    hidePromoPicker();
    state.activeSampleId = null;
    state.searchOverridden = false;
    state.liveOverrides = new Map();
    document.querySelectorAll(".showcase-card").forEach((b) => b.classList.remove("active"));

    state.game = liveGame;
    const defaultLens = gameHasElo(liveGame)
      ? "game"
      : (state.lens === "game" ? DEFAULT_BLANK_LENS : state.lens);
    state.lens =
      overrideLens && VALID_LENSES.has(overrideLens) && (overrideLens !== "game" || gameHasElo(liveGame))
        ? overrideLens
        : defaultLens;
    state.flipped = false;
    state.plyIdx = 0;
    clearImportForm();
    const strip = document.getElementById("progressStrip");
    if (strip) strip.classList.add("hidden");
    setTopDrawer(null);
    // Gracefully run Live Analysis for single-position FENs (0 plies) even if Full Game was triggered
    const willAnalyzeFull = Boolean(autoAnalyzeFull && liveGame.plies.length > 0 && !liveGame.is_scratch);
    if (willAnalyzeFull) setDeepDive(true);
    renderAll();
    if (willAnalyzeFull) {
      toggleFullGameAnalysis();
    } else {
      scheduleLiveAnalysis();
    }
  }

  const IMPORT_DETECTED_LABELS = {
    fen: "FEN detected",
    pgn: "PGN detected",
  };

  function classifyCurrentImport(rawOverride) {
    const raw = typeof rawOverride === "string"
      ? rawOverride
      : (document.getElementById("importInput")?.value || "");
    const eng = getEngine();
    if (eng && typeof eng.classifyImportInput === "function") {
      return eng.classifyImportInput(raw);
    }
    const text = raw.trim();
    if (!text) return { kind: "empty", value: "" };
    return {
      kind: "unknown",
      value: text,
      error: "Couldn't recognize that input. Paste a PGN or FEN position.",
    };
  }

  function syncImportButtons() {
    const fullBtn = document.getElementById("runFullAnalyzeBtn");
    const pill = document.getElementById("importDetectedPill");
    const classified = classifyCurrentImport();
    const label = IMPORT_DETECTED_LABELS[classified.kind] || "";
    if (pill) {
      pill.textContent = label;
      pill.classList.toggle("hidden", !label);
    }
    if (fullBtn) {
      fullBtn.disabled = classified.kind === "fen";
    }
  }

  async function loadCustomGameLive(autoAnalyzeFull = false) {
    const eng = getEngine();
    const rawInput = (document.getElementById("importInput")?.value || "").trim();
    const strip = document.getElementById("progressStrip");
    const label = document.getElementById("progressLabel");
    const btn = document.getElementById("runAnalyzeBtn");
    const fullBtn = document.getElementById("runFullAnalyzeBtn");

    const showImportStatus = (msg, isError = false) => {
      if (!strip || !label) return;
      strip.classList.remove("hidden");
      label.classList.toggle("is-error", isError);
      label.textContent = msg;
    };
    const hideImportStatus = () => {
      if (!strip || !label) return;
      strip.classList.add("hidden");
      label.classList.remove("is-error");
      label.textContent = "";
    };

    hideImportStatus();
    btn.disabled = true;
    if (fullBtn) fullBtn.disabled = true;

    try {
      if (!eng) throw new Error("Live browser engine is still initializing — try again in a moment.");
      const classified = eng.classifyImportInput(rawInput);

      if (classified.kind === "empty") {
        throw new Error("Paste a PGN or FEN position.");
      }
      if (classified.kind === "unknown") {
        throw new Error(classified.error || "Couldn't recognize that input. Paste a PGN or FEN position.");
      }

      let liveGame = null;
      const calPromise =
        autoAnalyzeFull && classified.kind !== "fen" && typeof eng.calibrateSpeed === "function" && !(eng.getSpeedCalibration && eng.getSpeedCalibration())
          ? eng.calibrateSpeed({ timeoutMs: 3500 })
          : null;

      if (classified.kind === "fen") {
        liveGame = eng.parseFenToLiveGame(classified.value);
      } else {
        liveGame = eng.parsePgnToLiveGame(classified.value);
      }

      if (autoAnalyzeFull && liveGame.plies.length > 0 && !liveGame.is_scratch) {
        if (calPromise && !(eng.getSpeedCalibration && eng.getSpeedCalibration())) {
          showImportStatus("Estimating speed for this device...");
          await calPromise;
        }
        hideImportStatus();
        setTopDrawer(null);
        openFullGameModal({ mode: "import", liveGame });
      } else {
        commitLoadedCustomGame(liveGame, null, false);
      }
    } catch (e) {
      showImportStatus(e.message || String(e), true);
    } finally {
      btn.disabled = false;
      syncImportButtons();
    }
  }

  function clearImportForm() {
    const inputEl = document.getElementById("importInput");
    if (inputEl) inputEl.value = "";
    const strip = document.getElementById("progressStrip");
    if (strip) strip.classList.add("hidden");
    syncImportButtons();
  }

  function resetToLanding() {
    closeFullGameModal();
    stopFullGameAnalysis();
    cancelActiveLiveWork();
    state.activeSampleId = null;
    state.game = null;
    state.variation = null;
    state.selectedSq = null;
    state.searchOverridden = false;
    state.liveOverrides = new Map();
    if (state.lens === "game") state.lens = DEFAULT_BLANK_LENS;
    state.plyIdx = 0;
    state.flipped = false;
    state.deepDive = false;
    hidePromoPicker();
    clearImportForm();
    const strip = document.getElementById("progressStrip");
    const label = document.getElementById("progressLabel");
    if (strip) strip.classList.add("hidden");
    if (label) label.classList.remove("is-error");
    document.querySelectorAll(".showcase-card").forEach((b) => b.classList.remove("active"));
    setTopDrawer(null);
    renderAll();
  }

  async function triggerExistingFullGameModal(btn) {
    if (!state.game || !state.game.is_live) return;
    if (state.fullGameRunning) {
      stopFullGameAnalysis({ paused: true });
      renderAll();
      scheduleLiveAnalysis();
      return;
    }
    const eng = getEngine();
    if (eng && typeof eng.calibrateSpeed === "function" && !(eng.getSpeedCalibration && eng.getSpeedCalibration())) {
      if (btn) {
        btn.dataset.calibrating = "1";
        btn.disabled = true;
        btn.textContent = "Estimating…";
      }
      await eng.calibrateSpeed({ timeoutMs: 3000 });
      if (btn) {
        delete btn.dataset.calibrating;
        btn.disabled = false;
      }
      syncFullGameBanners();
    }
    openFullGameModal({ mode: "existing" });
  }

  function handleFullGameActionBtn(btn) {
    if (!state.game || !state.game.is_live) return;
    if (state.fullGameRunning) {
      stopFullGameAnalysis({ paused: true });
      renderAll();
      scheduleLiveAnalysis();
      return;
    }
    if (state.fullGamePaused) {
      toggleFullGameAnalysis({ resuming: true });
      return;
    }
    triggerExistingFullGameModal(btn);
  }

  async function init() {
    attachBoardPointerHandlers();

    document.getElementById("promoOverlay").addEventListener("click", () => hidePromoPicker());

    document.getElementById("brandHomeLink").addEventListener("click", (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
      e.preventDefault();
      resetToLanding();
    });

    document.getElementById("btnFirst").addEventListener("click", () => goToPly(0));
    document.getElementById("btnPrev").addEventListener("click", stepBack);
    document.getElementById("btnNext").addEventListener("click", stepForward);
    document.getElementById("btnLast").addEventListener("click", () => {
      if (!state.game) return;
      if (state.variation) {
        cancelActiveLiveWork();
        state.variation.idx = state.variation.plies.length;
        renderAll();
        scheduleLiveAnalysis();
      } else {
        goToPly(state.game.plies.length);
      }
    });
    document.getElementById("btnFlip").addEventListener("click", () => { state.flipped = !state.flipped; renderAll(); });
    document.getElementById("btnExitVariation").addEventListener("click", () => exitVariation());
    const topFgBtn = document.getElementById("btnFullGameAction");
    if (topFgBtn) topFgBtn.addEventListener("click", () => handleFullGameActionBtn(topFgBtn));
    const deepFgBtn = document.getElementById("btnDeepFullGameAction");
    if (deepFgBtn) deepFgBtn.addEventListener("click", () => handleFullGameActionBtn(deepFgBtn));

    const fullGameModalEl = document.getElementById("fullGameModal");
    if (fullGameModalEl) {
      fullGameModalEl.addEventListener("click", (e) => {
        if (e.target === fullGameModalEl) closeFullGameModal();
      });
    }
    const closeFgBtn = document.getElementById("closeFullGameModalBtn");
    if (closeFgBtn) closeFgBtn.addEventListener("click", closeFullGameModal);
    const cancelFgBtn = document.getElementById("cancelFullGameModalBtn");
    if (cancelFgBtn) cancelFgBtn.addEventListener("click", closeFullGameModal);
    const confirmFgBtn = document.getElementById("confirmFullGameModalBtn");
    if (confirmFgBtn) confirmFgBtn.addEventListener("click", confirmFullGameModal);
    const fgPresetListEl = document.getElementById("fullGamePresetList");
    if (fgPresetListEl) {
      fgPresetListEl.addEventListener("change", (e) => {
        if (e.target && e.target.name === "fullGamePreset") {
          updateFullGameModalPresetSelection(e.target.value);
        }
      });
    }

    const ddBtn = document.getElementById("toggleDeepDiveBtn");
    ddBtn.addEventListener("click", () => {
      if (!state.game) return;
      setDeepDive(!state.deepDive);
      renderAll();
      if (state.deepDive) {
        scheduleLiveAnalysis(); // Kick off Stage 2 Opp MISS streaming!
        const ddStack = document.getElementById("deepDiveStack");
        const rect = ddStack.getBoundingClientRect();
        const overflow = rect.top + 220 - window.innerHeight;
        if (overflow > 0) window.scrollBy({ top: overflow, behavior: "smooth" });
      }
    });

    document.getElementById("toggleHelpBtn").addEventListener("click", () => setTopDrawer("helpDrawer"));
    document.getElementById("toggleShowcaseBtn").addEventListener("click", () => setTopDrawer("showcaseDrawer"));
    document.getElementById("toggleImportBtn").addEventListener("click", () => setTopDrawer("importDrawer"));
    TOP_DRAWERS.forEach(({ drawerId }) => {
      const modalEl = document.getElementById(drawerId);
      if (!modalEl) return;
      modalEl.addEventListener("click", (e) => {
        if (e.target === modalEl) setTopDrawer(null);
      });
    });
    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => setTopDrawer(null));
    });
    document.getElementById("runAnalyzeBtn").addEventListener("click", () => loadCustomGameLive(false));
    document.getElementById("runFullAnalyzeBtn").addEventListener("click", () => loadCustomGameLive(true));
    const importInputEl = document.getElementById("importInput");
    if (importInputEl) {
      importInputEl.addEventListener("keydown", (e) => {
        if (e.key !== "Enter") return;
        const val = importInputEl.value;
        const isSingleLine = !/[\r\n]/.test(val.trim());
        const kind = classifyCurrentImport(val).kind;
        if ((e.metaKey || e.ctrlKey) || (!e.shiftKey && isSingleLine && kind !== "pgn")) {
          e.preventDefault();
          loadCustomGameLive(false);
        }
      });
      importInputEl.addEventListener("input", () => {
        const strip = document.getElementById("progressStrip");
        if (strip) strip.classList.add("hidden");
        syncImportButtons();
      });
    }

    const toggleLensDrawer = () => {
      const drawer = document.getElementById("lensDrawer");
      const gear = document.getElementById("toggleLensSettingsBtn");
      const isOpen = !drawer.classList.toggle("hidden");
      gear.classList.toggle("active", isOpen);
      gear.setAttribute("aria-expanded", String(isOpen));
      const listEl = document.getElementById("movesList");
      if (listEl && state.game) scrollActiveMove(listEl, state.variation ? state.variation.idx : state.plyIdx);
    };
    document.getElementById("toggleLensSettingsBtn").addEventListener("click", toggleLensDrawer);

    document.getElementById("toggleEvalBar").addEventListener("change", (e) => {
      state.showEval = e.target.checked;
      renderAll();
      scheduleLiveAnalysis();
    });
    document.getElementById("toggleMissBar").addEventListener("change", (e) => {
      state.showMiss = e.target.checked;
      renderAll();
      scheduleLiveAnalysis();
    });

    document.getElementById("eloSelect").addEventListener("change", (e) => {
      if (VALID_LENSES.has(e.target.value)) {
        state.lens = e.target.value;
        renderAll();
        if (state.deepDive) scheduleLiveAnalysis();
      }
    });

    document.getElementById("searchPresetSelect").addEventListener("change", (e) => {
      const val = e.target.value;
      if (val === "cached") {
        state.searchOverridden = false;
        cancelActiveLiveWork();
        renderAll();
        scheduleLiveAnalysis();
        return;
      }
      const eng = getEngine();
      if ((eng && eng.searchPresets && eng.searchPresets[val]) || FALLBACK_SEARCH_PRESETS[val]) {
        state.searchPreset = val;
        if (state.game && state.game.is_live && state.game.full_game_preset) {
          state.searchOverridden = val !== state.game.full_game_preset;
        } else if (state.game && !state.game.is_live && !state.variation) {
          state.searchOverridden = true;
        }
        cancelActiveLiveWork();
        renderAll();
        scheduleLiveAnalysis();
      }
    });

    document.getElementById("evalLinesSelect").addEventListener("change", (e) => {
      const n = Number(e.target.value);
      if (!Number.isNaN(n) && n >= 1 && n <= 8) {
        state.evalLines = n;
        renderAll();
        scheduleLiveAnalysis();
      }
    });

    const timelineCanvasEl = document.getElementById("timelineCanvas");
    const timelineTipEl = document.getElementById("timelineTooltip");
    timelineCanvasEl.addEventListener("click", (e) => {
      if (!state.game) return;
      const rect = e.target.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      goToPly(Math.round(frac * state.game.plies.length));
    });
    timelineCanvasEl.addEventListener("mousemove", (e) => {
      if (!state.game || !state.game.plies.length || !timelineTipEl) return;
      const rect = timelineCanvasEl.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const idx = Math.round(frac * state.game.plies.length);
      const pt = getTimelinePointData(idx);
      if (!pt) return;
      if (state.timelineHoverIdx !== idx) {
        state.timelineHoverIdx = idx;
        renderTimelineAndSummary();
      }
      timelineTipEl.innerHTML = `${escapeHtml(pt.moveLabel)} · EVAL <strong>${escapeHtml(pt.evalStr)}</strong> · MISS <strong>${escapeHtml(pt.missStr)}</strong>`;
      timelineTipEl.classList.remove("hidden");
      const tipW = timelineTipEl.offsetWidth || 160;
      const relX = e.clientX - rect.left;
      const leftPx = Math.max(6, Math.min(rect.width - tipW - 6, relX - tipW / 2));
      timelineTipEl.style.left = `${leftPx}px`;
    });
    timelineCanvasEl.addEventListener("mouseleave", () => {
      if (timelineTipEl) timelineTipEl.classList.add("hidden");
      if (state.timelineHoverIdx !== null) {
        state.timelineHoverIdx = null;
        if (state.game && state.deepDive) renderTimelineAndSummary();
      }
    });

    window.addEventListener("keydown", (e) => {
      if (isFullGameModalOpen()) {
        if (e.key === "Escape") {
          e.preventDefault();
          closeFullGameModal();
        }
        return;
      }
      if (isAnyTopModalOpen()) {
        if (e.key === "Escape") {
          e.preventDefault();
          setTopDrawer(null);
        }
        return;
      }
      if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
      if (!state.game) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); stepBack(); }
      else if (e.key === "ArrowRight") { e.preventDefault(); stepForward(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); goToPly(0); }
      else if (e.key === "ArrowDown") {
        e.preventDefault();
        if (state.variation) {
          cancelActiveLiveWork();
          state.variation.idx = state.variation.plies.length;
          renderAll();
          scheduleLiveAnalysis();
        } else {
          goToPly(state.game.plies.length);
        }
      }
    });

    // Apply initial URL deep-link params (?game=...&ply=...&lens=...&deep=1)
    const urlParams = new URLSearchParams(window.location.search);
    const paramGame = (urlParams.get("game") || "").trim();
    const paramPlyRaw = urlParams.get("ply");
    const paramPly = paramPlyRaw !== null && /^\d+$/.test(paramPlyRaw) ? Number(paramPlyRaw) : null;
    const paramLens = (urlParams.get("lens") || "").trim();
    if (VALID_LENSES.has(paramLens)) {
      state.lens = paramLens;
      const eloSelect = document.getElementById("eloSelect");
      if (eloSelect) eloSelect.value = paramLens;
    }
    if (urlParams.get("deep") === "1") {
      setDeepDive(true);
    }

    try {
      const samplesUrl = IS_STATIC ? "./samples/index.json" : "/api/samples";
      const resp = await fetch(samplesUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.samples = data.samples || [];
      const bar = document.getElementById("showcaseBar");
      bar.innerHTML = state.samples
        .map(
          (s) =>
            `<button class="showcase-card" type="button" data-id="${escapeHtml(s.id)}"><span class="showcase-card-title">${escapeHtml(s.title)}</span><span class="showcase-card-sub">${escapeHtml(s.subtitle)}</span></button>`
        )
        .join("");
      bar.querySelectorAll(".showcase-card").forEach((btn) => {
        btn.addEventListener("click", () => loadSample(btn.dataset.id));
      });

      if (paramGame && state.samples.length > 0) {
        const exact = state.samples.find((s) => s.id === paramGame);
        const partial = state.samples.find((s) => s.id.toLowerCase().includes(paramGame.toLowerCase()));
        const target = exact || partial;
        if (target) {
          await loadSample(target.id, paramPly, VALID_LENSES.has(paramLens));
          return;
        }
      }
      renderAll();
    } catch (e) {
      console.error("Failed to fetch samples:", e);
      renderAll();
    }
  }

  // Wait for DOMContentLoaded so ES module `live_engine.js` is guaranteed initialized before `init()`
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
