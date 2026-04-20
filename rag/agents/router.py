from __future__ import annotations

from typing import Any


def select_next_agent(state: dict[str, Any]) -> dict[str, Any]:
    completed = state.get("completed_steps", [])
    plan = state.get("plan", {}) or {}
    critic = state.get("critic", {}) or {}
    loop_count = int(state.get("loop_count", 0))
    max_loops = int(plan.get("max_loops", 1))

    if "planner" not in completed:
        return {"next_agent": "planner", "reason": "初始化流程，先生成执行计划。"}

    if plan.get("use_analyst", False) and "analyst" not in completed:
        return {"next_agent": "analyst", "reason": "计划要求先做分析，再进入回答。"}

    if "answerer" not in completed or state.get("needs_new_draft", False):
        return {"next_agent": "answerer", "reason": "生成或重写答案草稿。"}

    if plan.get("use_critic", True) and "critic" not in completed:
        return {"next_agent": "critic", "reason": "答案草稿已完成，进入审查。"}

    if plan.get("use_critic", True):
        passed = not critic.get("needs_revision", False) and int(critic.get("score", 0)) >= int(plan.get("pass_score", 75))
        if not passed and loop_count < max_loops:
            return {"next_agent": "planner", "reason": "critic 未通过，回到 planner 进行下一轮规划。"}

    if plan.get("memory_writeback", True) and "memory_writer" not in completed:
        return {"next_agent": "memory_writer", "reason": "流程结束前写回高价值长期记忆。"}

    return {"next_agent": "end", "reason": "流程已结束。"}
