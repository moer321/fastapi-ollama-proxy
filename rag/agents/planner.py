from __future__ import annotations

from langchain_ollama import ChatOllama

from rag.core.cache import SimpleMemoryCache
from rag.core.runtime import get_rewrite_model
from rag.core.tracing import traceable


_REWRITE_CACHE = SimpleMemoryCache[str](maxsize=128)


@traceable(name="planner.rewrite_query")
def rewrite_query(*, question: str, model: str, temperature: float, last_query: str, retrieved_chunks: int, rewrite_model: str = "") -> str:
    selected_model = get_rewrite_model(model, rewrite_model)
    prompt = f"""
你是检索改写助手。
你的任务不是回答问题，而是把问题改写成更适合知识库检索的一句查询。
只输出改写后的查询本身。

原始问题：
{question}

上一轮查询：
{last_query}

上一轮命中文档片段数：
{retrieved_chunks}
""".strip()
    cache_key = (selected_model, round(float(temperature), 3), question, last_query, int(retrieved_chunks))

    def _build() -> str:
        planner = ChatOllama(model=selected_model, temperature=temperature)
        result = planner.invoke(prompt)
        rewritten = str(result.content or "").strip()
        return rewritten or question

    return _REWRITE_CACHE.get_or_set(cache_key, _build)
