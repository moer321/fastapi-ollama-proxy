from __future__ import annotations

from typing import Any

from rag.agents.answerer import draft_answer
from rag.core.conversation import build_conversation_question
from rag.core.runtime import measure_step
from rag.core.tracing import traceable
from rag.retrieval.hybrid import build_context_text, retrieve_chunks

INSUFFICIENT_MESSAGE = "当前知识库没有足够信息支持这个结论。"


@traceable(name="rag.run_rag")
def run_rag(question: str, model: str, top_k: int = 4, temperature: float = 0.3, history: list[Any] | None = None, collection_id: str | None = None) -> dict[str, Any]:
    timings: dict[str, float] = {}
    effective_question = build_conversation_question(question, history)
    retrieval = measure_step("retrieve", timings, retrieve_chunks, effective_question, top_k, collection_id)
    context_text = build_context_text(retrieval["contexts"])
    if not retrieval["contexts"]:
        return {"question": question, "effective_question": effective_question, "search_query": retrieval["search_query"], "answer": INSUFFICIENT_MESSAGE, "sources": retrieval["sources"], "quality": retrieval["quality"], "retrieved_chunks": retrieval["retrieved_chunks"], "retrieval_mode": retrieval.get("retrieval_mode", "dense"), "collection_id": collection_id, "timings": {**timings, "total": round(sum(timings.values()), 4)}, "early_stopped": True}
    answer = measure_step("answer", timings, draft_answer, question=effective_question, context_text=context_text, model=model, temperature=temperature)
    return {"question": question, "effective_question": effective_question, "search_query": retrieval["search_query"], "answer": answer, "sources": retrieval["sources"], "quality": retrieval["quality"], "retrieved_chunks": retrieval["retrieved_chunks"], "retrieval_mode": retrieval.get("retrieval_mode", "dense"), "collection_id": collection_id, "timings": {**timings, "total": round(sum(timings.values()), 4)}, "early_stopped": False}
