from __future__ import annotations

import json
import os
from typing import Any

from langchain_ollama import ChatOllama

from rag.core.cache import SimpleMemoryCache
from rag.core.conversation import normalize_history
from rag.core.runtime import get_fast_model
from rag.storage import ensure_all_collection_summaries, list_knowledge_bases


MODEL_ROUTER_CACHE = SimpleMemoryCache[dict[str, Any]](maxsize=128)


def _get_router_model(default_model: str) -> str:
    return os.getenv("OLLAMA_ROUTER_MODEL", "").strip() or get_fast_model(default_model)


def _history_preview(history: list[dict[str, str]]) -> str:
    if not history:
        return "无"
    return "\n".join(f"{'用户' if turn['role'] == 'user' else '助手'}: {turn['content']}" for turn in history[-4:])


def _extract_json_object(text: str) -> str:
    clean = (text or "").strip()
    if clean.startswith("```"):
        lines = clean.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        clean = "\n".join(lines).strip()
    start = clean.find("{")
    end = clean.rfind("}")
    return clean[start : end + 1] if start != -1 and end != -1 and end >= start else clean


def _knowledge_base_digest(default_model: str) -> list[dict[str, Any]]:
    collections = ensure_all_collection_summaries(default_model)
    if not collections:
        collections = list_knowledge_bases(default_model)
    return collections


def route_task(question: str, history: list[Any] | None = None, default_model: str = "", collection_id: str | None = None) -> dict[str, Any]:
    clean_question = str(question or "").strip()
    turns = normalize_history(history, max_turns=6)
    router_model = _get_router_model(default_model)
    knowledge_bases = _knowledge_base_digest(default_model)
    cache_key = (
        router_model,
        clean_question,
        collection_id or "",
        tuple((item["role"], item["content"]) for item in turns[-4:]),
        tuple((item.get("collection_id"), item.get("summary", "")) for item in knowledge_bases),
    )

    def _build() -> dict[str, Any]:
        llm = ChatOllama(model=router_model, temperature=0)
        kb_summary_text = "\n\n".join(
            [
                "\n".join(
                    [
                        f"collection_id: {item.get('collection_id')}",
                        f"name: {item.get('collection_name')}",
                        f"category: {item.get('category')}",
                        f"source_types: {', '.join(item.get('source_types') or [])}",
                        f"summary: {item.get('summary') or '无摘要'}",
                    ]
                )
                for item in knowledge_bases
            ]
        ) or "当前没有可用知识库。"
        prompt = f"""
你是知识路由决策 agent。你的任务不是回答问题，而是判断当前问题是否需要使用知识库，以及应该走哪条链路。
可选路由只有三个：chat、rag、agentic-rag。

最近对话上下文：
{_history_preview(turns)}

当前问题：
{clean_question}

用户显式指定的知识库：
{collection_id or '无'}

可用知识库摘要：
{kb_summary_text}

判断规则：
1. 如果问题主要依赖通用闲聊、身份说明、写作润色、纯观点交流，优先 chat
2. 如果问题明显需要某个知识库里的事实、情节、表格、业务数据，选择 rag 或 agentic-rag
3. 简单事实查询优先 rag；需要多步分析、总结、对比、追问衔接时优先 agentic-rag
4. 如果用户指定了知识库，优先在该知识库内判断
5. 如果没有任何知识库明显相关，可以返回 chat

请只输出 JSON：
{{
  "route": "chat | rag | agentic-rag",
  "reason": "一句中文原因",
  "confidence": 0.0,
  "collection_id": "knowledge-base-id or null",
  "knowledge_base_needed": true
}}
""".strip()
        result = llm.invoke(prompt)
        content = str(result.content or "").strip()
        try:
            data = json.loads(_extract_json_object(content))
        except json.JSONDecodeError:
            data = {}
        route = str(data.get("route", "chat")).strip()
        if route not in {"chat", "rag", "agentic-rag"}:
            route = "chat"
        resolved_collection_id = collection_id or str(data.get("collection_id", "")).strip() or None
        if resolved_collection_id and not any(item.get("collection_id") == resolved_collection_id for item in knowledge_bases):
            resolved_collection_id = None
        try:
            confidence = float(data.get("confidence", 0.55))
        except (TypeError, ValueError):
            confidence = 0.55
        knowledge_base_needed = bool(data.get("knowledge_base_needed", route in {"rag", "agentic-rag"}))
        selected_kb = next((item for item in knowledge_bases if item.get("collection_id") == resolved_collection_id), None)
        return {
            "route": route,
            "reason": str(data.get("reason", "")).strip() or "知识路由 agent 根据知识库摘要做出了当前判断。",
            "confidence": max(0.0, min(confidence, 1.0)),
            "signals": [f"kb_route_agent:{router_model}", f"knowledge_base_needed:{knowledge_base_needed}"],
            "source": "knowledge-route-agent",
            "router_model": router_model,
            "knowledge_base_needed": knowledge_base_needed,
            "collection_id": resolved_collection_id,
            "knowledge_base": selected_kb,
            "available_knowledge_bases": [
                {
                    "collection_id": item.get("collection_id"),
                    "collection_name": item.get("collection_name"),
                    "category": item.get("category"),
                    "source_types": item.get("source_types", []),
                    "summary_status": item.get("summary_status"),
                }
                for item in knowledge_bases
            ],
            "raw": content[:1200],
        }

    return MODEL_ROUTER_CACHE.get_or_set(cache_key, _build)
