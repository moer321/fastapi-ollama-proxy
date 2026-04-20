from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


MemoryType = Literal["profile", "preference", "fact", "task", "summary"]


class MemoryRecord(BaseModel):
    memory_id: str
    user_id: str = Field(default="anonymous")
    session_id: str = Field(default="default")
    type: MemoryType = Field(default="summary")
    content: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    source: str = Field(default="chat")
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    embedding: list[float] | None = None
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds"))
    updated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds"))
