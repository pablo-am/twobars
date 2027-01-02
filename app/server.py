"""FastAPI web server for TwoBars (EVAL + MISS) interactive chess game review."""
from __future__ import annotations

import glob
import json
import os
import re
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
import hashlib

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.analyzer import GameAnalyzerPool

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(ROOT_DIR, "static")
ENGINE_DIR = os.path.abspath(os.path.join(ROOT_DIR, "..", "docs", "static", "engine"))
SAMPLES_DIR = os.path.join(ROOT_DIR, "sample_games")

WORKERS = int(os.environ.get("APP_WORKERS", 6))
MAX_CACHE_GAMES = int(os.environ.get("APP_MAX_CACHE", 32))
pool = GameAnalyzerPool(workers=WORKERS)
_cache_lock = threading.Lock()
_pgn_cache: OrderedDict[str, str] = OrderedDict()
_analysis_cache: OrderedDict[str, dict] = OrderedDict()


def _lru_get(cache: OrderedDict, key: str):
    with _cache_lock:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _lru_set(cache: OrderedDict, key: str, val):
    with _cache_lock:
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > MAX_CACHE_GAMES:
            cache.popitem(last=False)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm worker pool in a background thread so HTTP binds immediately
    if not os.environ.get("APP_SKIP_WORKER_WARMUP"):
        threading.Thread(target=pool.start, daemon=True).start()
    yield
    pool.close()


app = FastAPI(title="TwoBars — EVAL + MISS Chess Analysis", lifespan=lifespan)
if os.path.isdir(ENGINE_DIR):
    app.mount("/static/engine", StaticFiles(directory=ENGINE_DIR), name="engine")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class AnalyzeRequest(BaseModel):
    pgn: str | None = None
    lichess_id: str | None = None


_RESERVED_PATHS = {"training", "analysis", "practice", "tournaments", "broadcast", "puzzles", "settings", "accounts"}


def _extract_lichess_id(raw: str) -> str:
    text = raw.strip()
    m = re.search(r"lichess\.org/(?:game/)?([A-Za-z0-9]{8})(?:[A-Za-z0-9]{4})?(?:[/?#]|$)", text)
    if m:
        gid = m.group(1)
        if gid.lower() not in _RESERVED_PATHS:
            return gid
        raise ValueError("Enter a Lichess game URL (not a training/study/analysis page).")
    if re.fullmatch(r"[A-Za-z0-9]{8}(?:[A-Za-z0-9]{4})?", text) and text[:8].lower() not in _RESERVED_PATHS:
        return text[:8]
    raise ValueError("Enter an 8-character Lichess game ID or URL (e.g. https://lichess.org/pyRqfxay).")


async def _fetch_lichess_pgn(game_id: str) -> str:
    cached = _lru_get(_pgn_cache, game_id)
    if cached is not None:
        return cached
    url = f"https://lichess.org/game/export/{game_id}?clocks=true&evals=false&opening=true"
    try:
        async with httpx.AsyncClient(
            timeout=15.0,
            headers={"User-Agent": "TwoBars/1.0 (https://twobars.org)"},
        ) as client:
            resp = await client.get(url, headers={"Accept": "application/x-chess-pgn"})
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Failed to contact Lichess API: {e}") from e
    if resp.status_code != 200 or "[Event" not in resp.text:
        raise HTTPException(status_code=404, detail=f"Could not fetch Lichess game '{game_id}'.")
    _lru_set(_pgn_cache, game_id, resp.text)
    return resp.text


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/samples")
async def list_samples():
    items = []
    for path in sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.json"))):
        with open(path) as f:
            data = json.load(f)
        items.append(
            {
                "id": os.path.basename(path).removesuffix(".json"),
                "title": data.get("showcase_title", f"{data['meta']['white']} vs. {data['meta']['black']}"),
                "subtitle": data.get("showcase_subtitle", ""),
                "highlight_ply": data.get("highlight_ply", 0),
                "meta": data["meta"],
            }
        )
    return {"samples": items}


@app.get("/api/samples/{sample_id}")
async def get_sample(sample_id: str):
    safe = re.sub(r"[^A-Za-z0-9_-]", "", sample_id)
    path = os.path.join(SAMPLES_DIR, f"{safe}.json")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Sample not found.")
    with open(path) as f:
        return json.load(f)


@app.post("/api/analyze")
async def analyze_game(req: AnalyzeRequest):
    pgn = (req.pgn or "").strip()
    if not pgn and req.lichess_id:
        try:
            gid = _extract_lichess_id(req.lichess_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        pgn = await _fetch_lichess_pgn(gid)
    if not pgn:
        raise HTTPException(status_code=400, detail="Provide either a PGN string or a Lichess game URL/ID.")

    try:
        meta, tasks = pool.parse_tasks(pgn)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    cache_key = hashlib.sha256(pgn.encode("utf-8")).hexdigest()
    cached_res = _lru_get(_analysis_cache, cache_key)
    if cached_res is not None:
        def cached_stream():
            yield json.dumps(cached_res) + "\n"

        return StreamingResponse(cached_stream(), media_type="application/x-ndjson")

    def event_stream():
        try:
            for ev in pool.analyze_tasks_iter(meta, tasks):
                if ev.get("type") == "result":
                    _lru_set(_analysis_cache, cache_key, ev)
                yield json.dumps(ev) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "detail": str(e)}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
