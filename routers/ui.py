from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse

from core.auth import verify_bearer_token


router = APIRouter()

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
PANEL_HTML_PATH = TEMPLATES_DIR / "panel_v6.html"
KB_MANAGER_HTML_PATH = TEMPLATES_DIR / "kb_manager_v2.html"
GUIDE_HTML_PATH = TEMPLATES_DIR / "guide_v5.html"
OLLAMA_LOG_PATH = Path(os.getenv("LOCALAPPDATA", "")) / "Ollama" / "server.log"


@router.get("/panel", response_class=HTMLResponse)
def panel() -> HTMLResponse:
    return HTMLResponse(PANEL_HTML_PATH.read_text(encoding="utf-8"))


@router.get("/kb", response_class=HTMLResponse)
def kb_manager() -> HTMLResponse:
    return HTMLResponse(KB_MANAGER_HTML_PATH.read_text(encoding="utf-8"))


@router.get("/guide", response_class=HTMLResponse)
def guide() -> HTMLResponse:
    return HTMLResponse(GUIDE_HTML_PATH.read_text(encoding="utf-8"))


def read_log_tail(path: Path, lines: int = 120) -> list[str]:
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return list(deque(handle, maxlen=max(lines, 1)))


@router.get("/logs/ollama", dependencies=[Depends(verify_bearer_token)])
def ollama_logs(lines: int = 120) -> dict[str, Any]:
    safe_lines = max(20, min(lines, 500))
    content_lines = read_log_tail(OLLAMA_LOG_PATH, safe_lines)
    return {
        "path": str(OLLAMA_LOG_PATH),
        "exists": OLLAMA_LOG_PATH.exists(),
        "lines": safe_lines,
        "content": "".join(content_lines),
        "last_modified": OLLAMA_LOG_PATH.stat().st_mtime if OLLAMA_LOG_PATH.exists() else None,
    }
