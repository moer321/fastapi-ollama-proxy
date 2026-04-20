from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

from rag.core.cache import SimpleMemoryCache
from rag.core.conversation import normalize_history
from rag.memory.schemas import MemoryRecord
from rag.memory.store import append_memory, create_memory_id, load_memories, save_memories
from rag.storage.documents import get_embeddings


_MEMORY_EMBED_CACHE = SimpleMemoryCache[list[float] | None](maxsize=128)


def _tokenize(text: str) -> list[str]:
    normalized = str(text or "").lower()
    word_tokens = re.findall(r"[a-z0-9_]+", normalized)
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", normalized)
    bigrams = ["".join(cjk_chars[i : i + 2]) for i in range(len(cjk_chars) - 1)]
    return [token for token in word_tokens + cjk_chars + bigrams if token.strip()]


def _build_query_text(question: str, history: list[Any] | None) -> str:
    turns = normalize_history(history, max_turns=4)
    history_text = "\n".join(turn["content"] for turn in turns)
    return f"{question}\n{history_text}".strip()


def _safe_embed_text(text: str) -> list[float] | None:
    cache_key = ("memory-embed", text.strip())

    def _build() -> list[float] | None:
        clean = text.strip()
        if not clean:
            return None
        try:
            return list(get_embeddings().embed_query(clean))
        except Exception:
            return None

    return _MEMORY_EMBED_CACHE.get_or_set(cache_key, _build)


def _cosine_similarity(vec1: list[float] | None, vec2: list[float] | None) -> float:
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def _ensure_memory_embeddings(memories: list[MemoryRecord]) -> list[MemoryRecord]:
    hydrated: list[MemoryRecord] = []
    updated = False
    for record in memories:
        if record.embedding:
            hydrated.append(record)
            continue
        embedding = _safe_embed_text(record.content)
        if embedding is None:
            hydrated.append(record)
            continue
        hydrated_record = record.model_copy(
            update={
                "embedding": embedding,
                "updated_at": datetime.utcnow().isoformat(timespec="seconds"),
            }
        )
        hydrated.append(hydrated_record)
        updated = True
    if updated:
        save_memories(hydrated)
    return hydrated


def _score_memory(record: MemoryRecord, query_tokens: list[str], query_embedding: list[float] | None) -> float:
    memory_tokens = _tokenize(" ".join([record.content, " ".join(record.tags)]))
    overlap = len(set(query_tokens) & set(memory_tokens)) if memory_tokens and query_tokens else 0
    token_score = overlap / max(len(set(query_tokens)), 1) if query_tokens else 0.0
    vector_score = max(_cosine_similarity(query_embedding, record.embedding), 0.0)
    freshness_bonus = 0.15 if record.type in {"preference", "profile"} else 0.0
    tag_bonus = 0.12 if overlap > 0 and record.tags else 0.0
    return token_score * 0.6 + vector_score * 0.9 + record.importance * 0.5 + freshness_bonus + tag_bonus


def search_memories(*, question: str, history: list[Any] | None = None, user_id: str = "anonymous", session_id: str = "default", limit: int = 5) -> list[MemoryRecord]:
    query_text = _build_query_text(question, history)
    query_tokens = _tokenize(query_text)
    query_embedding = _safe_embed_text(query_text)
    matched: list[tuple[float, MemoryRecord]] = []
    for record in _ensure_memory_embeddings(load_memories()):
        if record.user_id != user_id:
            continue
        if record.session_id not in {session_id, "shared", "default"} and record.type == "task":
            continue
        score = _score_memory(record, query_tokens, query_embedding)
        if score <= 0:
            continue
        matched.append((score, record))
    matched.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in matched[:limit]]


def build_memory_context(memories: list[MemoryRecord]) -> str:
    if not memories:
        return ""
    lines = []
    for item in memories:
        tags = f" | tags: {', '.join(item.tags)}" if item.tags else ""
        lines.append(f"[{item.type}{tags}] {item.content}")
    return "\n".join(lines)


def _extract_tags(question: str, answer: str) -> list[str]:
    tokens = _tokenize(f"{question} {answer}")
    seen: list[str] = []
    for token in tokens:
        if token not in seen and len(token) >= 2:
            seen.append(token)
        if len(seen) >= 8:
            break
    return seen


def _build_memory_candidates(question: str, answer: str) -> list[MemoryRecord]:
    text = f"Q: {question}\nA: {answer}".strip()
    return [
        MemoryRecord(
            memory_id=create_memory_id(),
            type="summary",
            content=text[:1200],
            tags=_extract_tags(question, answer),
            source="multi-agent",
            importance=0.65,
            created_at=datetime.utcnow().isoformat(timespec="seconds"),
            updated_at=datetime.utcnow().isoformat(timespec="seconds"),
        )
    ]


def maybe_remember_interaction(*, question: str, answer: str, user_id: str = "anonymous", session_id: str = "default") -> list[MemoryRecord]:
    clean_question = str(question or "").strip()
    clean_answer = str(answer or "").strip()
    if not clean_question or not clean_answer:
        return []
    if "当前知识库没有足够信息支持" in clean_answer:
        return []
    if len(clean_answer) < 20:
        return []

    saved: list[MemoryRecord] = []
    for candidate in _build_memory_candidates(clean_question, clean_answer):
        record = candidate.model_copy(update={"user_id": user_id, "session_id": session_id, "embedding": _safe_embed_text(candidate.content)})
        saved.append(append_memory(record))
    return saved
