from __future__ import annotations

from typing import Any


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def normalize_history(history: list[Any] | None, max_turns: int = 6) -> list[dict[str, str]]:
    if not history:
        return []
    turns: list[dict[str, str]] = []
    for item in history:
        if hasattr(item, "role") and hasattr(item, "content"):
            role = _clean_text(getattr(item, "role"))
            content = _clean_text(getattr(item, "content"))
        elif isinstance(item, dict):
            role = _clean_text(item.get("role"))
            content = _clean_text(item.get("content"))
        else:
            continue
        if role not in {"user", "assistant"} or not content:
            continue
        turns.append({"role": role, "content": content})
    return turns[-max_turns:]


def build_conversation_question(question: str, history: list[Any] | None, max_turns: int = 6) -> str:
    clean_question = _clean_text(question)
    turns = normalize_history(history, max_turns=max_turns)
    if not turns:
        return clean_question
    speaker_map = {"user": "用户", "assistant": "助手"}
    lines = [f"{speaker_map.get(turn['role'], turn['role'])}: {turn['content']}" for turn in turns]
    return "最近对话上下文：\n" + "\n".join(lines) + "\n\n当前问题：\n" + clean_question
