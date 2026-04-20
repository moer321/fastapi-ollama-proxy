from typing import Any

from pydantic import BaseModel, Field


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
