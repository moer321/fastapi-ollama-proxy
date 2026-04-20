from __future__ import annotations

from typing import Any

from rag.agents.answerer import draft_answer, revise_answer
from rag.agents.critic import review_answer
from rag.agents.planner import rewrite_query
from rag.core.conversation import build_conversation_question
from rag.core.runtime import measure_step
from rag.core.tracing import traceable
from rag.retrieval.hybrid import build_context_text, retrieve_chunks

INSUFFICIENT_ANSWER_MARKERS = ("当前知识库没有足够信息支持这个结论", "没有足够信息支持", "无法根据当前知识库", "知识库中未包含", "知识库未提及", "无法确定", "信息不足", "我不知道")


def _merge_retrieval(*, retrieval: dict[str, Any], retrieval_rounds: list[dict[str, Any]], merged_sources_by_key: dict[str, dict[str, Any]], merged_contexts_by_key: dict[str, dict[str, Any]]) -> None:
    retrieval_rounds.append({"round": len(retrieval_rounds) + 1, "query": retrieval["search_query"], "raw_query": retrieval["query"], "retrieved_chunks": retrieval["retrieved_chunks"], "quality": retrieval.get("quality", {}), "sources": retrieval["sources"]})
    for source in retrieval["sources"]:
        merged_sources_by_key.setdefault(f"{source.get('doc_id')}::{source.get('chunk_id')}", source)
    for context in retrieval["contexts"]:
        merged_contexts_by_key.setdefault(f"{context.get('doc_id')}::{context.get('chunk_id')}", context)


def _needs_rewrite_from_retrieval(retrieval: dict[str, Any], top_k: int) -> bool:
    quality = retrieval.get("quality", {})
    return retrieval["retrieved_chunks"] == 0 or quality.get("strong_hits", 0) < min(2, top_k) or float(quality.get("top_token_coverage", 0.0)) < 0.5 or float(quality.get("top_rerank_score", 0.0)) < 0.9


def _looks_insufficient(answer: str) -> bool:
    clean = str(answer or "").strip()
    return not clean or len(clean) <= 8 or any(marker in clean for marker in INSUFFICIENT_ANSWER_MARKERS)


def _build_empty_answer_critic() -> dict[str, Any]:
    return {"score": 0, "needs_revision": False, "feedback": "初稿答案为空，已提前停止，避免继续浪费模型调用。", "raw_review": "score: 0\nneeds_revision: no\nfeedback: 初稿答案为空，已提前停止，避免继续浪费模型调用。"}


def _build_insufficient_answer() -> str:
    return "当前知识库没有足够信息支持这个结论。"


@traceable(name="agentic.run_agentic_rag")
def run_agentic_rag(*, question: str, model: str, top_k: int = 4, temperature: float = 0.3, max_rounds: int = 2, history: list[Any] | None = None, rewrite_model: str = "", critic_model: str = "", collection_id: str | None = None) -> dict[str, Any]:
    timings: dict[str, float] = {}
    retrieval_rounds: list[dict[str, Any]] = []
    merged_sources_by_key: dict[str, dict[str, Any]] = {}
    merged_contexts_by_key: dict[str, dict[str, Any]] = {}
    rewrite_used = False
    effective_question = build_conversation_question(question, history)
    retrieval = measure_step("retrieve_round_1", timings, retrieve_chunks, effective_question, top_k, collection_id)
    _merge_retrieval(retrieval=retrieval, retrieval_rounds=retrieval_rounds, merged_sources_by_key=merged_sources_by_key, merged_contexts_by_key=merged_contexts_by_key)
    if max_rounds > 1 and _needs_rewrite_from_retrieval(retrieval, top_k):
        rewritten_query = measure_step("rewrite_query_round_2", timings, rewrite_query, question=effective_question, model=model, temperature=temperature, last_query=retrieval["search_query"], retrieved_chunks=retrieval["retrieved_chunks"], rewrite_model=rewrite_model)
        retrieval = measure_step("retrieve_round_2", timings, retrieve_chunks, rewritten_query, top_k, collection_id)
        _merge_retrieval(retrieval=retrieval, retrieval_rounds=retrieval_rounds, merged_sources_by_key=merged_sources_by_key, merged_contexts_by_key=merged_contexts_by_key)
        rewrite_used = True
    merged_sources = list(merged_sources_by_key.values())
    merged_contexts = list(merged_contexts_by_key.values())
    context_text = build_context_text(merged_contexts)
    if not merged_contexts:
        answer = _build_insufficient_answer()
        critic = {"score": 100, "needs_revision": False, "feedback": "没有检索到任何知识片段，已提前停止并返回信息不足。", "raw_review": "score: 100\nneeds_revision: no\nfeedback: 没有检索到任何知识片段，已提前停止并返回信息不足。"}
        return {"question": question, "effective_question": effective_question, "search_query": retrieval_rounds[-1]["query"] if retrieval_rounds else question, "answer": answer, "draft_answer": answer, "critic": critic, "retrieval_mode": "hybrid_rrf_plus_rerank", "collection_id": collection_id, "plan": {"strategy": "query_cleaner -> hybrid_retriever -> reranker -> planner(optional) -> answerer -> critic -> answerer(optional)", "max_rounds": max_rounds, "actual_rounds": len(retrieval_rounds), "rewrite_used": rewrite_used, "revision_used": False, "early_stopped": True, "early_stop_reason": "no_context", "retrieval_mode": "hybrid_rrf_plus_rerank"}, "retrieval_rounds": retrieval_rounds, "sources": merged_sources, "retrieved_chunks": len(merged_sources), "timings": {**timings, "total": round(sum(timings.values()), 4)}}
    initial_answer = measure_step("draft_answer", timings, draft_answer, question=effective_question, context_text=context_text, model=model, temperature=temperature)
    if _looks_insufficient(initial_answer) and not rewrite_used and max_rounds > len(retrieval_rounds):
        rewritten_query = measure_step("rewrite_query_after_insufficient", timings, rewrite_query, question=effective_question, model=model, temperature=temperature, last_query=retrieval["search_query"], retrieved_chunks=retrieval["retrieved_chunks"], rewrite_model=rewrite_model)
        retrieval = measure_step("retrieve_after_insufficient", timings, retrieve_chunks, rewritten_query, top_k, collection_id)
        _merge_retrieval(retrieval=retrieval, retrieval_rounds=retrieval_rounds, merged_sources_by_key=merged_sources_by_key, merged_contexts_by_key=merged_contexts_by_key)
        rewrite_used = True
        merged_sources = list(merged_sources_by_key.values())
        merged_contexts = list(merged_contexts_by_key.values())
        context_text = build_context_text(merged_contexts)
        initial_answer = measure_step("draft_answer_after_rewrite", timings, draft_answer, question=effective_question, context_text=context_text, model=model, temperature=temperature)
    if not initial_answer.strip():
        critic = _build_empty_answer_critic()
        return {"question": question, "effective_question": effective_question, "search_query": retrieval_rounds[-1]["query"] if retrieval_rounds else question, "answer": "", "draft_answer": "", "critic": critic, "retrieval_mode": "hybrid_rrf_plus_rerank", "collection_id": collection_id, "plan": {"strategy": "query_cleaner -> hybrid_retriever -> reranker -> planner(optional) -> answerer -> critic -> answerer(optional)", "max_rounds": max_rounds, "actual_rounds": len(retrieval_rounds), "rewrite_used": rewrite_used, "revision_used": False, "early_stopped": True, "early_stop_reason": "empty_draft", "retrieval_mode": "hybrid_rrf_plus_rerank"}, "retrieval_rounds": retrieval_rounds, "sources": merged_sources, "retrieved_chunks": len(merged_sources), "timings": {**timings, "total": round(sum(timings.values()), 4)}}
    critic = measure_step("critic_review", timings, review_answer, question=effective_question, context_text=context_text, draft_answer=initial_answer, model=model, temperature=temperature, critic_model=critic_model)
    final_answer = initial_answer
    revision_used = False
    if critic["needs_revision"] or critic["score"] < 75:
        final_answer = _build_insufficient_answer() if _looks_insufficient(initial_answer) else measure_step("revise_answer", timings, revise_answer, question=effective_question, context_text=context_text, draft_text=initial_answer, critic_feedback=critic["feedback"], model=model, temperature=temperature)
        revision_used = True
    return {"question": question, "effective_question": effective_question, "search_query": retrieval_rounds[-1]["query"] if retrieval_rounds else question, "answer": final_answer, "draft_answer": initial_answer, "critic": critic, "retrieval_mode": "hybrid_rrf_plus_rerank", "collection_id": collection_id, "plan": {"strategy": "query_cleaner -> hybrid_retriever -> reranker -> planner(optional) -> answerer -> critic -> answerer(optional)", "max_rounds": max_rounds, "actual_rounds": len(retrieval_rounds), "rewrite_used": rewrite_used, "revision_used": revision_used, "early_stopped": False, "retrieval_mode": "hybrid_rrf_plus_rerank"}, "retrieval_rounds": retrieval_rounds, "sources": merged_sources, "retrieved_chunks": len(merged_sources), "timings": {**timings, "total": round(sum(timings.values()), 4)}, "models": {"answer_model": model, "rewrite_model": rewrite_model or None, "critic_model": critic_model or None}}
