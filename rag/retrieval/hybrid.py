from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from rag.core.cache import SimpleMemoryCache
from rag.core.tracing import traceable
from rag.retrieval.reranker import rerank_chunks
from rag.storage.documents import load_chunk_records, load_vectorstore

NOISE_PATTERNS = ("请优先根据知识库回答", "请根据知识库回答", "请仅根据知识库回答", "不要编造")
QUERY_LABELS = {"用户问题：", "用户问题:", "当前问题：", "当前问题:", "最近对话上下文：", "相关历史问题：", "相关历史问题:"}
_RETRIEVE_CACHE = SimpleMemoryCache[dict[str, Any]](maxsize=128)


def normalize_retrieval_query(question: str) -> str:
    text = str(question or "").replace("\r\n", "\n").strip()
    filtered_lines: list[str] = []
    for line in text.splitlines():
        clean = line.strip()
        if not clean or clean in QUERY_LABELS:
            continue
        for prefix in ("用户：", "用户:", "助手：", "助手:", "- "):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :].strip()
                break
        if any(pattern in clean for pattern in NOISE_PATTERNS):
            continue
        filtered_lines.append(clean)
    normalized = " ".join(filtered_lines) if filtered_lines else text
    return re.sub(r"\s+", " ", normalized).strip()


def _tokenize(text: str) -> list[str]:
    normalized = text.lower()
    word_tokens = re.findall(r"[a-z0-9_]+", normalized)
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", normalized)
    bigrams = ["".join(cjk_chars[i : i + 2]) for i in range(len(cjk_chars) - 1)]
    return [token for token in word_tokens + cjk_chars + bigrams if token.strip()]


def _dense_retrieve(question: str, top_k: int, collection_id: str | None = None) -> list[dict[str, Any]]:
    vectorstore = load_vectorstore()
    raw_hits = vectorstore.similarity_search_with_score(question, k=max(top_k * 4, top_k))
    results: list[dict[str, Any]] = []
    for document, score in raw_hits:
        if collection_id and document.metadata.get("collection_id") != collection_id:
            continue
        results.append(
            {
                "doc_id": document.metadata.get("doc_id"),
                "chunk_id": document.metadata.get("chunk_id"),
                "filename": document.metadata.get("filename"),
                "content": document.page_content,
                "dense_score": float(score),
                "collection_id": document.metadata.get("collection_id"),
                "category": document.metadata.get("category"),
                "source_type": document.metadata.get("source_type"),
            }
        )
        if len(results) >= top_k:
            break
    for rank, item in enumerate(results, start=1):
        item["dense_rank"] = rank
    return results


def _lexical_retrieve(question: str, top_k: int, collection_id: str | None = None) -> list[dict[str, Any]]:
    chunks = load_chunk_records(collection_id=collection_id)
    if not chunks:
        return []
    query_tokens = _tokenize(question)
    if not query_tokens:
        return []
    document_frequency: Counter[str] = Counter()
    tokenized_chunks: list[tuple[dict[str, Any], list[str]]] = []
    for chunk in chunks:
        tokens = _tokenize(chunk.get("text", ""))
        tokenized_chunks.append((chunk, tokens))
        for token in set(tokens):
            document_frequency[token] += 1
    total_docs = max(len(tokenized_chunks), 1)
    query_counter = Counter(query_tokens)
    scored: list[dict[str, Any]] = []
    for chunk, tokens in tokenized_chunks:
        if not tokens:
            continue
        token_counter = Counter(tokens)
        score = 0.0
        for token, query_tf in query_counter.items():
            if token not in token_counter:
                continue
            idf = math.log((total_docs + 1) / (document_frequency[token] + 1)) + 1.0
            score += token_counter[token] * query_tf * idf
        if score > 0:
            scored.append(
                {
                    "doc_id": chunk.get("doc_id"),
                    "chunk_id": chunk.get("chunk_id"),
                    "filename": chunk.get("filename"),
                    "content": chunk.get("text", ""),
                    "lexical_score": score,
                    "collection_id": chunk.get("collection_id"),
                    "category": chunk.get("category"),
                    "source_type": chunk.get("source_type"),
                }
            )
    scored.sort(key=lambda item: item["lexical_score"], reverse=True)
    top_items = scored[:top_k]
    for rank, item in enumerate(top_items, start=1):
        item["lexical_rank"] = rank
    return top_items


def _merge_hybrid(dense_results: list[dict[str, Any]], lexical_results: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    def add_result(item: dict[str, Any], source: str) -> None:
        key = f"{item.get('doc_id')}::{item.get('chunk_id')}"
        merged.setdefault(key, {"doc_id": item.get("doc_id"), "chunk_id": item.get("chunk_id"), "filename": item.get("filename"), "content": item.get("content", ""), "dense_rank": None, "dense_score": None, "lexical_rank": None, "lexical_score": None, "hybrid_score": 0.0})
        rank = item.get("dense_rank") if source == "dense" else item.get("lexical_rank")
        if source == "dense":
            merged[key]["dense_rank"] = item.get("dense_rank")
            merged[key]["dense_score"] = item.get("dense_score")
        else:
            merged[key]["lexical_rank"] = item.get("lexical_rank")
            merged[key]["lexical_score"] = item.get("lexical_score")
        if rank:
            merged[key]["hybrid_score"] += 1.0 / (60 + rank)
    for item in dense_results:
        add_result(item, "dense")
    for item in lexical_results:
        add_result(item, "lexical")
    merged_items = list(merged.values())
    merged_items.sort(key=lambda item: item["hybrid_score"], reverse=True)
    return merged_items[:top_k]


def _build_quality_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {"top_rerank_score": float(results[0].get("rerank_score", 0.0)) if results else 0.0, "top_token_coverage": float(results[0].get("token_coverage", 0.0)) if results else 0.0, "strong_hits": sum(1 for item in results if float(item.get("token_coverage", 0.0)) >= 0.5 or float(item.get("rerank_score", 0.0)) >= 1.0)}


@traceable(name="retriever.retrieve_chunks")
def retrieve_chunks(question: str, top_k: int = 4, collection_id: str | None = None) -> dict[str, Any]:
    search_query = normalize_retrieval_query(question)
    cache_key = (search_query, int(top_k), collection_id or "")
    def _build() -> dict[str, Any]:
        dense_results = _dense_retrieve(search_query, top_k=top_k, collection_id=collection_id)
        lexical_results = _lexical_retrieve(search_query, top_k=top_k, collection_id=collection_id)
        hybrid_results = _merge_hybrid(dense_results, lexical_results, top_k=top_k)
        reranked_results = rerank_chunks(question=search_query, candidates=hybrid_results, top_k=top_k)
        sources: list[dict[str, Any]] = []
        contexts: list[dict[str, Any]] = []
        for rank, item in enumerate(reranked_results, start=1):
            base = {"rank": rank, "doc_id": item.get("doc_id"), "chunk_id": item.get("chunk_id"), "filename": item.get("filename"), "hybrid_score": item.get("hybrid_score"), "rerank_score": item.get("rerank_score"), "rerank_rank": item.get("rerank_rank"), "token_coverage": item.get("token_coverage"), "dense_rank": item.get("dense_rank"), "dense_score": item.get("dense_score"), "lexical_rank": item.get("lexical_rank"), "lexical_score": item.get("lexical_score"), "collection_id": item.get("collection_id"), "category": item.get("category"), "source_type": item.get("source_type")}
            sources.append({**base, "content_preview": item.get("content", "")[:220]})
            contexts.append({**base, "content": item.get("content", "")})
        return {"query": question, "search_query": search_query, "retrieved_chunks": len(sources), "sources": sources, "contexts": contexts, "quality": _build_quality_summary(reranked_results), "retrieval_mode": "hybrid_rrf_plus_rerank", "collection_id": collection_id}
    return _RETRIEVE_CACHE.get_or_set(cache_key, _build)


def build_context_text(contexts: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[来源: {item.get('filename')} | chunk: {item.get('chunk_id')} | rank: {item.get('rank')}]\n{item.get('content', '')}" for item in contexts)
