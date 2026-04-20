from __future__ import annotations

import json
from typing import Any

from langchain_ollama import ChatOllama

from rag.agents.agency_executor import run_agency_agent
from rag.agents.agency_selector import select_agency_agents
from rag.agents.analyst import analyze_evidence
from rag.agents.answerer import draft_answer, revise_answer
from rag.agents.critic import review_answer
from rag.agents.graph_router import select_next_graph_agent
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
        speaker = "User" if turn["role"] == "user" else "Assistant"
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
    capability_whitelist: list[str] | None = None,
    capability_blacklist: list[str] | None = None,
) -> dict[str, Any]:
    planner_model = get_rewrite_model(model, rewrite_model)
    llm = ChatOllama(model=planner_model, temperature=temperature)
    prompt = f"""
You are the planner in a manager-orchestrated multi-agent workflow.
Given the current user question, recent conversation, long-term memory, and optional critic feedback,
return only valid JSON for the manager.

Question:
{question}

Recent conversation:
{history_text or "None"}

Long-term memory:
{memory_text or "None"}

Critic feedback:
{critic_feedback or "None"}

Capability whitelist:
{", ".join(capability_whitelist or []) or "None"}

Capability blacklist:
{", ".join(capability_blacklist or []) or "None"}

Return JSON with this shape:
{{
  "task_type": "chat | explain | summarize | task | review",
  "use_specialist": true,
  "use_analyst": false,
  "use_critic": true,
  "memory_needed": true,
  "memory_writeback": true,
  "specialist_count": 1,
  "required_capabilities": ["backend", "review"],
  "preferred_agents": ["engineering-backend-architect"],
  "specialist_task": "one short sentence describing the delegated task",
  "pass_score": 75,
  "max_loops": {max_loops},
  "reason": "short reason",
  "graph": {{
    "nodes": ["planner", "specialist", "answerer", "critic", "memory_writer", "end"],
    "edges": ["planner->specialist", "specialist->answerer", "answerer->critic", "critic->memory_writer", "critic->planner", "memory_writer->end"]
  }}
}}
""".strip()
    result = llm.invoke(prompt)
    content = str(result.content or "").strip()
    try:
        data = json.loads(_extract_json_object(content))
    except json.JSONDecodeError:
        data = {}

    graph = data.get("graph")
    if not isinstance(graph, dict):
        graph = {}
    nodes = graph.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        nodes = ["planner", "specialist", "answerer", "critic", "memory_writer", "end"]
    edges = graph.get("edges")
    if not isinstance(edges, list) or not edges:
        edges = [
            "planner->specialist",
            "specialist->answerer",
            "answerer->critic",
            "critic->memory_writer",
            "critic->planner",
            "memory_writer->end",
        ]

    use_specialist = bool(data.get("use_specialist", True))
    use_analyst = bool(data.get("use_analyst", False))
    use_critic = bool(data.get("use_critic", True))
    memory_writeback = bool(data.get("memory_writeback", True))

    normalized_nodes = ["planner"]
    if use_specialist:
        normalized_nodes.append("specialist")
    if use_analyst:
        normalized_nodes.append("analyst")
    normalized_nodes.append("answerer")
    if use_critic:
        normalized_nodes.append("critic")
    if memory_writeback:
        normalized_nodes.append("memory_writer")
    normalized_nodes.append("end")

    if not nodes:
        nodes = normalized_nodes
    else:
        nodes = [node for node in nodes if node in normalized_nodes]
        for node in normalized_nodes:
            if node not in nodes:
                nodes.append(node)

    return {
        "task_type": str(data.get("task_type", "task")).strip() or "task",
        "use_specialist": use_specialist,
        "use_analyst": use_analyst,
        "use_critic": use_critic,
        "memory_needed": bool(data.get("memory_needed", True)),
        "memory_writeback": memory_writeback,
        "specialist_count": max(1, min(int(data.get("specialist_count", 1)), 3)),
        "required_capabilities": [str(item).strip().lower() for item in data.get("required_capabilities", []) if str(item).strip()],
        "preferred_agents": [str(item).strip().lower() for item in data.get("preferred_agents", []) if str(item).strip()],
        "specialist_task": str(data.get("specialist_task", "")).strip() or question,
        "pass_score": int(data.get("pass_score", 75)),
        "max_loops": int(data.get("max_loops", max_loops)),
        "reason": str(data.get("reason", "")).strip() or "Generated a default graph plan for this task.",
        "graph": {"nodes": nodes, "edges": edges},
        "planner_model": planner_model,
        "capability_whitelist": [str(item).strip().lower() for item in (capability_whitelist or []) if str(item).strip()],
        "capability_blacklist": [str(item).strip().lower() for item in (capability_blacklist or []) if str(item).strip()],
        "raw": content[:2000],
    }


def _assemble_answer_context(
    *,
    memory_text: str,
    history_text: str,
    analyst_text: str,
    specialist_text: str,
) -> str:
    blocks: list[str] = []
    if history_text.strip():
        blocks.append("[Recent conversation]\n" + history_text.strip())
    if memory_text.strip():
        blocks.append("[Long-term memory]\n" + memory_text.strip())
    if analyst_text.strip():
        blocks.append("[Analyst notes]\n" + analyst_text.strip())
    if specialist_text.strip():
        blocks.append("[Specialist outputs]\n" + specialist_text.strip())
    return "\n\n".join(blocks)


def _specialist_summary(outputs: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for item in outputs:
        blocks.append(f"{item.get('name', item.get('agent_id', '-'))}: {str(item.get('content', '')).strip()}")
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
    capability_whitelist: list[str] | None = None,
    capability_blacklist: list[str] | None = None,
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
        "specialists": [],
        "completed_steps": [],
        "transitions": [],
        "loop_count": 0,
        "needs_new_draft": False,
        "saved_memories": [],
    }

    while True:
        route = select_next_graph_agent(state)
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
                capability_whitelist=capability_whitelist,
                capability_blacklist=capability_blacklist,
            )
            if state["loop_count"] > 0:
                state["needs_new_draft"] = True
                state["specialists"] = []
                state["analyst_notes"] = ""
                state["completed_steps"] = [
                    step for step in state["completed_steps"] if step not in {"specialist", "analyst", "answerer", "critic"}
                ]
            state["completed_steps"].append("planner")
            continue

        if next_agent == "specialist":
            selected_agents = measure_step(
                f"specialist_select_{state['loop_count'] + 1}",
                timings,
                select_agency_agents,
                question=effective_question,
                required_capabilities=state["plan"].get("required_capabilities", []),
                preferred_agents=state["plan"].get("preferred_agents", []),
                task_type=state["plan"].get("task_type", "task"),
                limit=state["plan"].get("specialist_count", 1),
                capability_whitelist=state["plan"].get("capability_whitelist", capability_whitelist or []),
                capability_blacklist=state["plan"].get("capability_blacklist", capability_blacklist or []),
            )
            specialist_outputs: list[dict[str, Any]] = []
            for index, candidate in enumerate(selected_agents, start=1):
                result = measure_step(
                    f"specialist_run_{state['loop_count'] + 1}_{index}",
                    timings,
                    run_agency_agent,
                    agent_id=candidate["agent_id"],
                    task=state["plan"].get("specialist_task", effective_question),
                    question=effective_question,
                    history_text=history_text,
                    memory_text=memory_text,
                    analyst_text=state.get("analyst_notes", ""),
                    prior_outputs=specialist_outputs,
                    model=model,
                    temperature=temperature,
                )
                result["selection_score"] = candidate["score"]
                result["selection_reason"] = candidate["reason"]
                specialist_outputs.append(result)
            state["specialists"] = specialist_outputs
            state["completed_steps"].append("specialist")
            continue

        if next_agent == "analyst":
            specialist_text = _specialist_summary(state.get("specialists", []))
            state["analyst_notes"] = measure_step(
                f"analyst_{state['loop_count'] + 1}",
                timings,
                analyze_evidence,
                question=effective_question,
                context_text="\n\n".join(block for block in [history_text, specialist_text] if block.strip()),
                memory_text=memory_text,
                model=model,
                temperature=temperature,
            )
            state["completed_steps"].append("analyst")
            continue

        if next_agent == "answerer":
            specialist_text = _specialist_summary(state.get("specialists", []))
            answer_context = _assemble_answer_context(
                memory_text=memory_text,
                history_text=history_text,
                analyst_text=state.get("analyst_notes", ""),
                specialist_text=specialist_text,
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
            specialist_text = _specialist_summary(state.get("specialists", []))
            answer_context = _assemble_answer_context(
                memory_text=memory_text,
                history_text=history_text,
                analyst_text=state.get("analyst_notes", ""),
                specialist_text=specialist_text,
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
            passed = not state["critic"].get("needs_revision", False) and int(state["critic"].get("score", 0)) >= int(
                state["plan"].get("pass_score", 75)
            )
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
            "planner_reason": state["plan"].get("reason", ""),
            "required_capabilities": state["plan"].get("required_capabilities", []),
            "preferred_agents": state["plan"].get("preferred_agents", []),
            "specialists": state.get("specialists", []),
            "analyst_notes": state.get("analyst_notes", ""),
        },
        "timings": {**timings, "total": round(sum(timings.values()), 4)},
    }
