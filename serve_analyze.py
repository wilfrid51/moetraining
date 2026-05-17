#!/usr/bin/env python3
"""
Serve `analyze.py` HTML over HTTP with FastAPI + uvicorn.

  cd /root/workspace/training
  pip install -r requirements-analyze-serve.txt
  python serve_analyze.py --host 0.0.0.0 --port 8765

Then open http://<server-ip>:8765/ from another machine (open firewall / security group).

Security: this is unauthenticated; do not expose publicly without a reverse proxy + auth.
"""
from __future__ import annotations

import argparse
import os
import sys

try:
    from fastapi import FastAPI, Query
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
except ImportError as e:
    print(
        "Missing deps. Run: pip install -r requirements-analyze-serve.txt\n"
        f"({e})",
        file=sys.stderr,
    )
    raise SystemExit(1) from e

from analyze import DEFAULT_URL, fetch_dashboard, html_report, text_report

app = FastAPI(title="Teutonic SN3 dashboard mirror", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index(url: str = Query(default=DEFAULT_URL, description="dashboard.json URL")) -> str:
    data = fetch_dashboard(url)
    return html_report(data, url)


@app.get("/text", response_class=PlainTextResponse)
def text_page(url: str = Query(default=DEFAULT_URL)) -> str:
    data = fetch_dashboard(url)
    return text_report(data)


@app.get("/raw.json")
def raw_json(url: str = Query(default=DEFAULT_URL)):
    return JSONResponse(fetch_dashboard(url))


def main() -> None:
    p = argparse.ArgumentParser(description="Serve Teutonic dashboard analyze HTML via uvicorn")
    p.add_argument("--host", default=os.environ.get("ANALYZE_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("ANALYZE_PORT", "8765")))
    p.add_argument("--reload", action="store_true", help="Dev only: auto-reload on code change")
    args = p.parse_args()

    import uvicorn

    uvicorn.run(
        "serve_analyze:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
