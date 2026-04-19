import os
from typing import Any

import requests
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field


def get_env(name: str, default: str = "") -> str:
    value = os.getenv(name, default).strip()
    return value


OLLAMA_BASE_URL = get_env("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
API_BEARER_TOKEN = get_env("API_BEARER_TOKEN", "")
REQUEST_TIMEOUT = int(get_env("REQUEST_TIMEOUT", "300"))


app = FastAPI(
    title="Ollama FastAPI Proxy",
    version="1.0.0",
    description="A thin authenticated FastAPI wrapper around a local Ollama service.",
)


class GenerateRequest(BaseModel):
    model: str = Field(..., description="Ollama model name, for example llama3")
    prompt: str = Field(..., description="Prompt text sent to the model")
    stream: bool = Field(default=False, description="Whether Ollama should stream")
    options: dict[str, Any] | None = Field(
        default=None, description="Optional Ollama generation options"
    )


class ChatMessage(BaseModel):
    role: str = Field(..., description="chat role: system, user, or assistant")
    content: str = Field(..., description="message content")


class ChatRequest(BaseModel):
    model: str = Field(..., description="Ollama model name, for example llama3")
    messages: list[ChatMessage] = Field(..., min_length=1)
    stream: bool = Field(default=False, description="Whether Ollama should stream")
    options: dict[str, Any] | None = Field(
        default=None, description="Optional Ollama chat options"
    )


def verify_bearer_token(authorization: str | None = Header(default=None)) -> None:
    if not API_BEARER_TOKEN:
        return

    expected = f"Bearer {API_BEARER_TOKEN}"
    if authorization != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token",
        )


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


@app.get("/health")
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


@app.post("/api/llm/generate", dependencies=[Depends(verify_bearer_token)])
def generate(req: GenerateRequest) -> Any:
    payload: dict[str, Any] = {
        "model": req.model,
        "prompt": req.prompt,
        "stream": req.stream,
    }
    if req.options is not None:
        payload["options"] = req.options
    return post_to_ollama("/api/generate", payload)


@app.post("/api/llm/chat", dependencies=[Depends(verify_bearer_token)])
def chat(req: ChatRequest) -> Any:
    payload: dict[str, Any] = {
        "model": req.model,
        "messages": [message.model_dump() for message in req.messages],
        "stream": req.stream,
    }
    if req.options is not None:
        payload["options"] = req.options
    return post_to_ollama("/api/chat", payload)
