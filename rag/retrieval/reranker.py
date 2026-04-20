from __future__ import annotations

from collections import Counter
from typing import Any


def _tokenize_for_rerank(text: str) -> list[str]:
    text = text.lower()
    ascii_tokens: list[str] = []
    current: list[str] = []
    for ch in text:
        if ch.isalnum() or ch == "_":
            current.append(ch)
        elif current:
            ascii_tokens.append("".join(current))
            current = []
    if current:
        ascii_tokens.append("".join(current))
    cjk_chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
    cjk_bigrams = ["".join(cjk_chars[i : i + 2]) for i in range(len(cjk_chars) - 1)]
    return [token for token in ascii_tokens + cjk_chars + cjk_bigrams if token.strip()]


def rerank_chunks(*, question: str, candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    query_tokens = _tokenize_for_rerank(question)
    query_counter = Counter(query_tokens)
    reranked: list[dict[str, Any]] = []
    for item in candidates:
        content_counter = Counter(_tokenize_for_rerank(item.get("content", "")))
        overlap = sum(min(count, content_counter.get(token, 0)) for token, count in query_counter.items())
        coverage = overlap / max(sum(query_counter.values()), 1) if query_counter else 0.0
        enriched = dict(item)
        enriched["token_coverage"] = coverage
        enriched["rerank_score"] = float(item.get("hybrid_score", 0.0)) + coverage * 2.0
        reranked.append(enriched)
    reranked.sort(key=lambda row: row["rerank_score"], reverse=True)
    final_items = reranked[:top_k]
    for rank, item in enumerate(final_items, start=1):
        item["rerank_rank"] = rank
    return final_items
