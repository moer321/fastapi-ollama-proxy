from __future__ import annotations

from langchain_ollama import ChatOllama

from rag.core.debug import write_debug_log
from rag.core.tracing import traceable


@traceable(name="analyst.analyze_evidence")
def analyze_evidence(
    *,
    question: str,
    context_text: str,
    memory_text: str,
    model: str,
    temperature: float,
) -> str:
    llm = ChatOllama(model=model, temperature=temperature)
    prompt = f"""
你是多 agent 系统里的分析员。
你的任务不是直接给最终回答，而是基于知识库证据和记忆，提炼可靠结论、冲突点和回答要点。
如果证据不足，要明确指出缺口。

用户问题：
{question}

长期/会话记忆：
{memory_text or "无相关记忆"}

知识库上下文：
{context_text or "无相关知识库片段"}

请输出一段简洁中文分析，包含：
1. 目前能确认的事实
2. 需要谨慎对待或信息不足的点
3. 给最终回答者的建议
""".strip()
    result = llm.invoke(prompt)
    content = str(result.content or "").strip()
    write_debug_log(
        "analyst.analyze",
        {
            "model": model,
            "temperature": temperature,
            "question": question,
            "memory_length": len(memory_text),
            "context_length": len(context_text),
            "content_length": len(content),
            "content_preview": content[:500],
        },
    )
    return content
