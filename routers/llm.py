from __future__ import annotations

from typing import Any

import requests
from fastapi import APIRouter, Depends

from clients.ollama import get_from_ollama, post_to_ollama
from core.auth import verify_bearer_token
from core.config import OLLAMA_BASE_URL, REQUEST_TIMEOUT
from schemas.llm import ChatRequest, GenerateRequest


router = APIRouter()


@router.get("/health", dependencies=[Depends(verify_bearer_token)])
def health() -> dict[str, str]:
    try:
        response = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=min(REQUEST_TIMEOUT, 10),
        )
        response.raise_for_status()
        return {"status": "ok", "ollama": "reachable"}
    except requests.RequestException:
        return {"status": "degraded", "ollama": "unreachable"}


@router.post("/api/llm/generate", dependencies=[Depends(verify_bearer_token)])
def generate(req: GenerateRequest) -> Any:
    payload: dict[str, Any] = {
        "model": req.model,
        "prompt": req.prompt,
        "stream": req.stream,
    }
    if req.options is not None:
        payload["options"] = req.options
    return post_to_ollama("/api/generate", payload)


@router.post("/api/llm/chat", dependencies=[Depends(verify_bearer_token)])
def chat(req: ChatRequest) -> Any:
    payload: dict[str, Any] = {
        "model": req.model,
        "messages": [message.model_dump() for message in req.messages],
        "stream": req.stream,
    }
    if req.options is not None:
        payload["options"] = req.options
    return post_to_ollama("/api/chat", payload)


@router.get("/api/llm/models", dependencies=[Depends(verify_bearer_token)])
def models() -> dict[str, Any]:
    return get_from_ollama("/api/tags")
