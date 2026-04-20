from __future__ import annotations

from typing import Any

from langchain_ollama import ChatOllama

from rag.core.debug import write_debug_log
from rag.core.runtime import get_critic_model
from rag.core.tracing import traceable


@traceable(name="critic.review_answer")
def review_answer(*, question: str, context_text: str, draft_answer: str, model: str, temperature: float, critic_model: str = "") -> dict[str, Any]:
    selected_model = get_critic_model(model, critic_model)
    llm = ChatOllama(model=selected_model, temperature=temperature)
    prompt = f"""
你是答案审查员。请根据用户问题和知识库上下文，审查草稿答案是否可靠。
请严格按如下格式输出：
score: 0-100
needs_revision: yes/no
feedback: 一句中文反馈

用户问题：
{question}

知识库上下文：
{context_text}

草稿答案：
{draft_answer}
""".strip()
    result = llm.invoke(prompt)
    content = str(result.content or "").strip()
    write_debug_log("critic.review", {"model": selected_model, "temperature": temperature, "question": question, "context_length": len(context_text), "draft_length": len(draft_answer), "content_length": len(content), "content_preview": content[:500]})
    score = 60
    needs_revision = False
    feedback = content or "审查模型未返回结构化结果。"
    for line in content.splitlines():
        clean = line.strip()
        lower = clean.lower()
        if lower.startswith("score:"):
            try:
                score = int(clean.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif lower.startswith("needs_revision:"):
            needs_revision = clean.split(":", 1)[1].strip().lower() in {"yes", "true", "1"}
        elif lower.startswith("feedback:"):
            feedback = clean.split(":", 1)[1].strip() or feedback
    return {"score": score, "needs_revision": needs_revision, "feedback": feedback, "raw_review": content}
