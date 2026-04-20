from __future__ import annotations

import json
import uuid
from pathlib import Path

from rag.memory.schemas import MemoryRecord


BASE_DIR = Path(__file__).resolve().parent.parent.parent
MEMORY_DIR = BASE_DIR / "data" / "memory"
MEMORY_PATH = MEMORY_DIR / "memories.json"


def ensure_memory_dir() -> None:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)


def load_memories() -> list[MemoryRecord]:
    ensure_memory_dir()
    if not MEMORY_PATH.exists():
        return []
    rows = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
    return [MemoryRecord.model_validate(item) for item in rows]


def save_memories(memories: list[MemoryRecord]) -> None:
    ensure_memory_dir()
    MEMORY_PATH.write_text(
        json.dumps([item.model_dump() for item in memories], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def create_memory_id() -> str:
    return f"mem_{uuid.uuid4().hex[:12]}"


def append_memory(record: MemoryRecord) -> MemoryRecord:
    memories = load_memories()
    memories.append(record)
    save_memories(memories)
    return record


def list_memories(
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    limit: int | None = None,
) -> list[MemoryRecord]:
    memories = load_memories()
    if user_id is not None:
        memories = [item for item in memories if item.user_id == user_id]
    if session_id is not None:
        memories = [item for item in memories if item.session_id == session_id]
    memories.sort(key=lambda item: item.updated_at, reverse=True)
    if limit is not None:
        memories = memories[:limit]
    return memories


def clear_memories(
    *,
    user_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, int]:
    memories = load_memories()
    before = len(memories)

    if user_id is None and session_id is None:
        kept: list[MemoryRecord] = []
    else:
        kept = []
        for item in memories:
            matches_user = user_id is None or item.user_id == user_id
            matches_session = session_id is None or item.session_id == session_id
            if matches_user and matches_session:
                continue
            kept.append(item)

    save_memories(kept)
    return {"cleared": before - len(kept), "remaining": len(kept)}
