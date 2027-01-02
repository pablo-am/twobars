"""Build the zero-cost static GitHub Pages demo into `docs/` from `app/static/` and `app/sample_games/`.

Single source of truth:
  * Copies `app/static/{style.css, pieces.js, app.js, maia_worker.js, live_engine.js, favicon.svg, og-image.png}` into `docs/static/`.
  * Writes `docs/index.html` with relative `./static/` URLs and `window.TWOBARS_STATIC = true;`.
  * Copies curated showcase JSONs into `docs/samples/` and writes `docs/samples/index.json`
    matching `/api/samples`'s exact response schema.
  * Creates `docs/.nojekyll` and `docs/CNAME` (`twobars.org`) for GitHub Pages custom-domain hosting.

Usage:
  .venv/bin/python scripts/build_static_demo.py
"""
from __future__ import annotations

import glob
import json
import os
import shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATIC_SRC = os.path.join(ROOT, "app", "static")
SAMPLES_SRC = os.path.join(ROOT, "app", "sample_games")
DOCS_DIR = os.path.join(ROOT, "docs")
CUSTOM_DOMAIN = "twobars.org"


def main():
    os.makedirs(os.path.join(DOCS_DIR, "static"), exist_ok=True)
    samples_out = os.path.join(DOCS_DIR, "samples")
    if os.path.exists(samples_out):
        shutil.rmtree(samples_out)
    os.makedirs(samples_out, exist_ok=True)

    # 1. Copy static assets (leaving docs/static/engine/ untouched)
    for fname in ("style.css", "pieces.js", "app.js", "maia_worker.js", "live_engine.js", "favicon.svg", "og-image.png"):
        src = os.path.join(STATIC_SRC, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(DOCS_DIR, "static", fname))

    # 2. Rewrite index.html for static relative paths + TWOBARS_STATIC flag
    with open(os.path.join(STATIC_SRC, "index.html"), encoding="utf-8") as f:
        html = f.read()
    html = html.replace('href="/static/', 'href="./static/')
    html = html.replace('src="/static/', 'src="./static/')
    html = html.replace(
        '<script src="./static/pieces.js',
        '<script>window.TWOBARS_STATIC = true;</script>\n  <script src="./static/pieces.js',
    )
    with open(os.path.join(DOCS_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    # 3. Export curated public showcase JSONs (never personal *_pablo_* files)
    items = []
    for path in sorted(glob.glob(os.path.join(SAMPLES_SRC, "*.json"))):
        base = os.path.basename(path)
        if "_pablo_" in base:
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        shutil.copy2(path, os.path.join(samples_out, base))
        items.append(
            {
                "id": base.removesuffix(".json"),
                "title": data.get("showcase_title", f"{data['meta']['white']} vs. {data['meta']['black']}"),
                "subtitle": data.get("showcase_subtitle", ""),
                "highlight_ply": data.get("highlight_ply", 0),
                "meta": data["meta"],
            }
        )

    with open(os.path.join(samples_out, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"samples": items}, f, indent=2)

    with open(os.path.join(DOCS_DIR, ".nojekyll"), "w", encoding="utf-8") as f:
        f.write("")

    with open(os.path.join(DOCS_DIR, "CNAME"), "w", encoding="utf-8") as f:
        f.write(f"{CUSTOM_DOMAIN}\n")

    print(f"Built static TwoBars demo in {DOCS_DIR}/ ({CUSTOM_DOMAIN}) with {len(items)} showcases:")
    for it in items:
        print(f"  - {it['id']}: {it['title']}")


if __name__ == "__main__":
    main()
