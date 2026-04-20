from __future__ import annotations

from typing import Any

from rag.agents.analyst import analyze_evidence
from rag.agents.answerer import draft_answer, revise_answer
from rag.agents.critic import review_answer
from rag.agents.planner import rewrite_query
from rag.core.conversation import build_conversation_question
from rag.core.runtime import measure_step
from rag.core.tracing import traceable
from rag.memory import build_memory_context, maybe_remember_interaction, search_memories
from rag.retrieval.hybrid import build_context_text, retrieve_chunks


INSUFFICIENT_ANSWER_MARKERS = (
    "当前知识库没有足够信息支持这个结论",
    "没有足够信息支持",
    "无法根据当前知识库",
    "知识库中未包含",
    "知识库未提及",
    "无法确定",
    "信息不足",
    "我不知道",
)


def _looks_insufficient(answer: str) -> bool:
    clean = str(answer or "").strip()
    return not clean or len(clean) <= 8 or any(marker in clean for marker in INSUFFICIENT_ANSWER_MARKERS)


def _assemble_final_context(*, memory_text: str, retrieval_text: str, analyst_text: str) -> str:
    blocks: list[str] = []
    if memory_text.strip():
        blocks.append("【相关记忆】\n" + memory_text.strip())
    if retrieval_text.strip():
        blocks.append("【知识库证据】\n" + retrieval_text.strip())
    if analyst_text.strip():
        blocks.append("【分析员结论】\n" + analyst_text.strip())
    return "\n\n".join(blocks)


@traceable(name="agentic.run_multi_agent_rag")
def run_multi_agent_rag(
    *,
    question: str,
    model: str,
    top_k: int = 4,
    temperature: float = 0.3,
    max_rounds: int = 2,
    history: list[Any] | None = None,
    rewrite_model: str = "",
    critic_model: str = "",
    user_id: str = "anonymous",
    session_id: str = "default",
    enable_memory: bool = True,
    memory_limit: int = 5,
    collection_id: str | None = None,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    effective_question = build_conversation_question(question, history)

    related_memories = (
        measure_step(
            "memory_search",
            timings,
            search_memories,
            question=question,
            history=history,
            user_id=user_id,
            session_id=session_id,
            limit=memory_limit,
        )
        if enable_memory
        else []
    )
    memory_text = build_memory_context(related_memories)

    planned_query = measure_step(
        "planner_query",
        timings,
        rewrite_query,
        question=effective_question,
        model=model,
        temperature=temperature,
        last_query=question,
        retrieved_chunks=0,
        rewrite_model=rewrite_model,
    )

    retrieval = measure_step("retrieve", timings, retrieve_chunks, planned_query, top_k, collection_id)
    retrieval_text = build_context_text(retrieval["contexts"])

    analyst_text = measure_step(
        "analyst_review",
        timings,
        analyze_evidence,
        question=effective_question,
        context_text=retrieval_text,
        memory_text=memory_text,
        model=model,
        temperature=temperature,
    )

    final_context = _assemble_final_context(
        memory_text=memory_text,
        retrieval_text=retrieval_text,
        analyst_text=analyst_text,
    )

    draft = measure_step(
        "draft_answer",
        timings,
        draft_answer,
        question=effective_question,
        context_text=final_context,
        model=model,
        temperature=temperature,
    )

    if _looks_insufficient(draft) and max_rounds > 1:
        second_query = measure_step(
            "planner_query_round_2",
            timings,
            rewrite_query,
            question=effective_question,
            model=model,
            temperature=temperature,
            last_query=planned_query,
            retrieved_chunks=retrieval["retrieved_chunks"],
            rewrite_model=rewrite_model,
        )
        retrieval = measure_step("retrieve_round_2", timings, retrieve_chunks, second_query, top_k, collection_id)
        retrieval_text = build_context_text(retrieval["contexts"])
        analyst_text = measure_step(
            "analyst_review_round_2",
            timings,
            analyze_evidence,
            question=effective_question,
            context_text=retrieval_text,
            memory_text=memory_text,
            model=model,
            temperature=temperature,
        )
        final_context = _assemble_final_context(
            memory_text=memory_text,
            retrieval_text=retrieval_text,
            analyst_text=analyst_text,
        )
        draft = measure_step(
            "draft_answer_round_2",
            timings,
            draft_answer,
            question=effective_question,
            context_text=final_context,
            model=model,
            temperature=temperature,
        )
        planned_query = second_query

    critic = measure_step(
        "critic_review",
        timings,
        review_answer,
        question=effective_question,
        context_text=final_context,
        draft_answer=draft,
        model=model,
        temperature=temperature,
        critic_model=critic_model,
    )

    final_answer = draft
    revision_used = False
    if critic["needs_revision"] or critic["score"] < 75:
        final_answer = measure_step(
            "revise_answer",
            timings,
            revise_answer,
            question=effective_question,
            context_text=final_context,
            draft_text=draft,
            critic_feedback=critic["feedback"],
            model=model,
            temperature=temperature,
        )
        revision_used = True

    saved_memories = (
        measure_step(
            "memory_write",
            timings,
            maybe_remember_interaction,
            question=question,
            answer=final_answer,
            user_id=user_id,
            session_id=session_id,
        )
        if enable_memory
        else []
    )

    return {
        "mode": "multi-agent",
        "question": question,
        "effective_question": effective_question,
        "search_query": planned_query,
        "answer": final_answer,
        "draft_answer": draft,
        "critic": critic,
        "sources": retrieval["sources"],
        "retrieved_chunks": retrieval["retrieved_chunks"],
        "retrieval_mode": retrieval.get("retrieval_mode", "hybrid_rrf_plus_rerank"),
        "memory": {
            "enabled": enable_memory,
            "user_id": user_id,
            "session_id": session_id,
            "related_count": len(related_memories),
            "related": [item.model_dump() for item in related_memories],
            "saved_count": len(saved_memories),
            "saved": [item.model_dump() for item in saved_memories],
        },
        "collection_id": collection_id,
        "agents": {
            "manager": "workflow.multi_agent",
            "planner_query": planned_query,
            "analyst_notes": analyst_text,
            "revision_used": revision_used,
        },
        "timings": {**timings, "total": round(sum(timings.values()), 4)},
    }
