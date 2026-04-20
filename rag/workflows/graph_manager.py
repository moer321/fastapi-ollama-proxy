from __future__ import annotations

import json
from typing import Any

from langchain_ollama import ChatOllama

from rag.agents.analyst import analyze_evidence
from rag.agents.answerer import draft_answer, revise_answer
from rag.agents.critic import review_answer
from rag.agents.router import select_next_agent
from rag.core.conversation import build_conversation_question, normalize_history
from rag.core.runtime import get_rewrite_model, measure_step
from rag.core.tracing import traceable
from rag.memory import build_memory_context, maybe_remember_interaction, search_memories


def _build_chat_context(history: list[Any] | None) -> str:
    turns = normalize_history(history, max_turns=8)
    if not turns:
        return ""
    lines = []
    for turn in turns:
        speaker = "用户" if turn["role"] == "user" else "助手"
        lines.append(f"{speaker}: {turn['content']}")
    return "\n".join(lines)


def _extract_json_object(text: str) -> str:
    clean = str(text or "").strip()
    start = clean.find("{")
    end = clean.rfind("}")
    return clean[start : end + 1] if start != -1 and end != -1 and end >= start else clean


def plan_graph_task(
    *,
    question: str,
    memory_text: str,
    history_text: str,
    model: str,
    temperature: float,
    rewrite_model: str = "",
    max_loops: int = 1,
    critic_feedback: str = "",
) -> dict[str, Any]:
    planner_model = get_rewrite_model(model, rewrite_model)
    llm = ChatOllama(model=planner_model, temperature=temperature)
    prompt = f"""
你是多 Agent 图编排系统里的 planner。
请根据用户问题、会话历史、长期记忆和可选的 critic 反馈，输出一个执行计划。
只输出 JSON，不要输出解释。

用户问题：
{question}

会话历史：
{history_text or "无"}

长期记忆：
{memory_text or "无"}

critic 反馈：
{critic_feedback or "无"}

请输出：
{{
  "task_type": "chat | explain | summarize | task",
  "use_analyst": true,
  "use_critic": true,
  "memory_needed": true,
  "memory_writeback": true,
  "pass_score": 75,
  "max_loops": {max_loops},
  "reason": "一句中文原因",
  "graph": {{
    "nodes": ["planner", "analyst", "answerer", "critic", "memory_writer", "end"],
    "edges": ["planner->analyst", "analyst->answerer", "answerer->critic", "critic->memory_writer", "critic->planner", "memory_writer->end"]
  }}
}}
""".strip()
    result = llm.invoke(prompt)
    content = str(result.content or "").strip()
    try:
        data = json.loads(_extract_json_object(content))
    except json.JSONDecodeError:
        data = {}
    return {
        "task_type": str(data.get("task_type", "chat")).strip() or "chat",
        "use_analyst": bool(data.get("use_analyst", True)),
        "use_critic": bool(data.get("use_critic", True)),
        "memory_needed": bool(data.get("memory_needed", True)),
        "memory_writeback": bool(data.get("memory_writeback", True)),
        "pass_score": int(data.get("pass_score", 75)),
        "max_loops": int(data.get("max_loops", max_loops)),
        "reason": str(data.get("reason", "")).strip() or "根据当前问题生成默认图流程。",
        "graph": data.get(
            "graph",
            {
                "nodes": ["planner", "analyst", "answerer", "critic", "memory_writer", "end"],
                "edges": ["planner->analyst", "analyst->answerer", "answerer->critic", "critic->memory_writer", "critic->planner", "memory_writer->end"],
            },
        ),
        "planner_model": planner_model,
        "raw": content[:2000],
    }


def _assemble_answer_context(*, memory_text: str, history_text: str, analyst_text: str) -> str:
    blocks: list[str] = []
    if history_text.strip():
        blocks.append("【最近会话】\n" + history_text.strip())
    if memory_text.strip():
        blocks.append("【长期记忆】\n" + memory_text.strip())
    if analyst_text.strip():
        blocks.append("【分析员结论】\n" + analyst_text.strip())
    return "\n\n".join(blocks)


@traceable(name="agentic.run_graph_manager")
def run_graph_manager(
    *,
    question: str,
    model: str,
    temperature: float = 0.3,
    history: list[Any] | None = None,
    user_id: str = "anonymous",
    session_id: str = "default",
    enable_memory: bool = True,
    memory_limit: int = 5,
    rewrite_model: str = "",
    critic_model: str = "",
    max_loops: int = 1,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    effective_question = build_conversation_question(question, history)
    history_text = _build_chat_context(history)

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

    state: dict[str, Any] = {
        "question": question,
        "effective_question": effective_question,
        "history_text": history_text,
        "memory_text": memory_text,
        "plan": {},
        "draft_answer": "",
        "answer": "",
        "critic": {},
        "analyst_notes": "",
        "completed_steps": [],
        "transitions": [],
        "loop_count": 0,
        "needs_new_draft": False,
        "saved_memories": [],
    }

    while True:
        route = select_next_agent(state)
        next_agent = route["next_agent"]
        state["transitions"].append(
            {
                "from": state["completed_steps"][-1] if state["completed_steps"] else "start",
                "to": next_agent,
                "reason": route["reason"],
            }
        )

        if next_agent == "end":
            break

        if next_agent == "planner":
            critic_feedback = state.get("critic", {}).get("feedback", "") if state["loop_count"] > 0 else ""
            state["plan"] = measure_step(
                f"planner_{state['loop_count'] + 1}",
                timings,
                plan_graph_task,
                question=effective_question,
                memory_text=memory_text,
                history_text=history_text,
                model=model,
                temperature=temperature,
                rewrite_model=rewrite_model,
                max_loops=max_loops,
                critic_feedback=critic_feedback,
            )
            if state["loop_count"] > 0:
                state["needs_new_draft"] = True
                state["completed_steps"] = [step for step in state["completed_steps"] if step not in {"analyst", "answerer", "critic"}]
            state["completed_steps"].append("planner")
            continue

        if next_agent == "analyst":
            state["analyst_notes"] = measure_step(
                f"analyst_{state['loop_count'] + 1}",
                timings,
                analyze_evidence,
                question=effective_question,
                context_text=history_text,
                memory_text=memory_text,
                model=model,
                temperature=temperature,
            )
            state["completed_steps"].append("analyst")
            continue

        if next_agent == "answerer":
            answer_context = _assemble_answer_context(
                memory_text=memory_text,
                history_text=history_text,
                analyst_text=state.get("analyst_notes", ""),
            )
            if state.get("critic") and state.get("draft_answer"):
                state["draft_answer"] = measure_step(
                    f"revise_answer_{state['loop_count'] + 1}",
                    timings,
                    revise_answer,
                    question=effective_question,
                    context_text=answer_context,
                    draft_text=state["draft_answer"],
                    critic_feedback=state["critic"].get("feedback", ""),
                    model=model,
                    temperature=temperature,
                )
            else:
                state["draft_answer"] = measure_step(
                    f"draft_answer_{state['loop_count'] + 1}",
                    timings,
                    draft_answer,
                    question=effective_question,
                    context_text=answer_context,
                    model=model,
                    temperature=temperature,
                )
            state["answer"] = state["draft_answer"]
            state["needs_new_draft"] = False
            state["completed_steps"].append("answerer")
            continue

        if next_agent == "critic":
            answer_context = _assemble_answer_context(
                memory_text=memory_text,
                history_text=history_text,
                analyst_text=state.get("analyst_notes", ""),
            )
            state["critic"] = measure_step(
                f"critic_{state['loop_count'] + 1}",
                timings,
                review_answer,
                question=effective_question,
                context_text=answer_context,
                draft_answer=state["draft_answer"],
                model=model,
                temperature=temperature,
                critic_model=critic_model,
            )
            state["completed_steps"].append("critic")
            passed = not state["critic"].get("needs_revision", False) and int(state["critic"].get("score", 0)) >= int(state["plan"].get("pass_score", 75))
            if not passed and state["loop_count"] < int(state["plan"].get("max_loops", max_loops)):
                state["loop_count"] += 1
            continue

        if next_agent == "memory_writer":
            state["saved_memories"] = (
                measure_step(
                    "memory_write",
                    timings,
                    maybe_remember_interaction,
                    question=question,
                    answer=state["answer"],
                    user_id=user_id,
                    session_id=session_id,
                )
                if enable_memory and state["plan"].get("memory_writeback", True)
                else []
            )
            state["completed_steps"].append("memory_writer")
            continue

    return {
        "mode": "graph-agent",
        "question": question,
        "effective_question": effective_question,
        "answer": state["answer"],
        "draft_answer": state["draft_answer"],
        "critic": state["critic"],
        "memory": {
            "enabled": enable_memory,
            "user_id": user_id,
            "session_id": session_id,
            "related_count": len(related_memories),
            "related": [item.model_dump() for item in related_memories],
            "saved_count": len(state["saved_memories"]),
            "saved": [item.model_dump() for item in state["saved_memories"]],
        },
        "graph": {
            "plan": state["plan"],
            "completed_steps": state["completed_steps"],
            "transitions": state["transitions"],
            "loop_count": state["loop_count"],
        },
        "agents": {
            "manager": "workflow.graph_manager",
            "analyst_notes": state.get("analyst_notes", ""),
            "planner_reason": state["plan"].get("reason", ""),
        },
        "timings": {**timings, "total": round(sum(timings.values()), 4)},
    }
