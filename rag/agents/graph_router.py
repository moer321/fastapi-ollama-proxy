from __future__ import annotations

from typing import Any


def select_next_graph_agent(state: dict[str, Any]) -> dict[str, Any]:
    completed = state.get("completed_steps", [])
    plan = state.get("plan", {}) or {}
    critic = state.get("critic", {}) or {}
    loop_count = int(state.get("loop_count", 0))
    max_loops = int(plan.get("max_loops", 1))

    if "planner" not in completed:
        return {"next_agent": "planner", "reason": "initialize the workflow plan first"}

    if plan.get("use_specialist", False) and "specialist" not in completed:
        return {"next_agent": "specialist", "reason": "planner requested one or more specialist agents"}

    if plan.get("use_analyst", False) and "analyst" not in completed:
        return {"next_agent": "analyst", "reason": "planner requested analysis before answer drafting"}

    if "answerer" not in completed or state.get("needs_new_draft", False):
        return {"next_agent": "answerer", "reason": "draft or revise the final answer"}

    if plan.get("use_critic", True) and "critic" not in completed:
        return {"next_agent": "critic", "reason": "review the drafted answer before finishing"}

    if plan.get("use_critic", True):
        passed = not critic.get("needs_revision", False) and int(critic.get("score", 0)) >= int(plan.get("pass_score", 75))
        if not passed and loop_count < max_loops:
            return {"next_agent": "planner", "reason": "critic requested a new planning loop"}

    if plan.get("memory_writeback", True) and "memory_writer" not in completed:
        return {"next_agent": "memory_writer", "reason": "persist high-value memories before ending"}

    return {"next_agent": "end", "reason": "workflow completed"}
