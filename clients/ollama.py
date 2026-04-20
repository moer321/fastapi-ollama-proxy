from typing import Any

import requests
from fastapi import HTTPException

from core.config import OLLAMA_BASE_URL, REQUEST_TIMEOUT


def post_to_ollama(path: str, payload: dict[str, Any]) -> Any:
    url = f"{OLLAMA_BASE_URL}{path}"
    try:
        response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        raise HTTPException(status_code=502, detail=detail) from exc
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503, detail=f"Failed to reach Ollama: {exc}"
        ) from exc


def get_from_ollama(path: str) -> Any:
    url = f"{OLLAMA_BASE_URL}{path}"
    try:
        response = requests.get(url, timeout=min(REQUEST_TIMEOUT, 10))
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        raise HTTPException(status_code=502, detail=detail) from exc
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503, detail=f"Failed to reach Ollama: {exc}"
        ) from exc
