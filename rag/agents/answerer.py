from __future__ import annotations

from langchain_ollama import ChatOllama

from rag.core.debug import write_debug_log
from rag.core.tracing import traceable

INSUFFICIENT_MESSAGE = "当前知识库没有足够信息支持这个结论。"


@traceable(name="answerer.draft_answer")
def draft_answer(*, question: str, context_text: str, model: str, temperature: float) -> str:
    llm = ChatOllama(model=model, temperature=temperature)
    prompt = f"""
你是一个基于本地知识库回答问题的中文助手。
请优先依据给定上下文回答。
如果上下文不足，请明确回复：{INSUFFICIENT_MESSAGE}
不要编造上下文中不存在的事实。

用户问题：
{question}

知识库上下文：
{context_text}
""".strip()
    result = llm.invoke(prompt)
    content = str(result.content or "").strip()
    write_debug_log("answerer.draft", {"model": model, "temperature": temperature, "question": question, "context_length": len(context_text), "content_length": len(content), "content_preview": content[:500]})
    return content


@traceable(name="answerer.revise_answer")
def revise_answer(*, question: str, context_text: str, draft_text: str, critic_feedback: str, model: str, temperature: float) -> str:
    llm = ChatOllama(model=model, temperature=temperature)
    prompt = f"""
你是一个中文答案修订助手。
请根据知识库上下文和审查意见，修订下面的答案。
如果证据不足，请明确承认信息不足，不要编造事实。

用户问题：
{question}

知识库上下文：
{context_text}

原始答案：
{draft_text}

审查意见：
{critic_feedback}
""".strip()
    result = llm.invoke(prompt)
    content = str(result.content or "").strip()
    write_debug_log("answerer.revise", {"model": model, "temperature": temperature, "question": question, "context_length": len(context_text), "draft_length": len(draft_text), "content_length": len(content), "content_preview": content[:500]})
    return content
