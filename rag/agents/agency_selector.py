from __future__ import annotations

import re
from typing import Any

from rag.agents.agency_registry import AgencyAgentSpec, list_agency_agents


_TASK_HINTS: dict[str, set[str]] = {
    "chat": {"communication"},
    "explain": {"analysis", "writing"},
    "summarize": {"analysis", "writing"},
    "task": {"implementation", "planning"},
    "review": {"review", "quality"},
}


def _question_terms(question: str) -> set[str]:
    lowered = (question or "").lower()
    terms = set(re.findall(r"[a-z][a-z0-9_-]{1,}", lowered))
    if any(token in lowered for token in {"fastapi", "api", "backend", "router"}):
        terms.update({"backend", "api"})
    if any(token in lowered for token in {"review", "critic", "audit", "qa", "test"}):
        terms.update({"review", "qa", "testing"})
    if any(token in lowered for token in {"design", "ui", "ux", "frontend"}):
        terms.update({"design", "ui", "frontend"})
    if "memory" in lowered:
        terms.update({"memory", "context"})
    if "rag" in lowered:
        terms.update({"retrieval", "search"})
    return terms


def _score_agent(
    spec: AgencyAgentSpec,
    *,
    required_capabilities: set[str],
    preferred_agents: set[str],
    question_terms: set[str],
    task_type: str,
) -> tuple[float, dict[str, Any]]:
    spec_tags = set(spec.capability_tags)
    spec_keywords = set(spec.keywords)
    capability_hits = required_capabilities & spec_tags
    keyword_hits = question_terms & (spec_tags | spec_keywords)
    preferred_hit = spec.agent_id in preferred_agents
    task_hits = _TASK_HINTS.get(task_type, set()) & spec_tags

    score = 0.0
    score += len(capability_hits) * 3.0
    score += len(keyword_hits) * 1.35
    score += len(task_hits) * 1.25
    score += 4.0 if preferred_hit else 0.0
    score += 0.5 if spec.category in {"engineering", "testing", "design", "specialized"} else 0.0

    reason_bits: list[str] = []
    if capability_hits:
        reason_bits.append(f"capability={','.join(sorted(capability_hits))}")
    if keyword_hits:
        reason_bits.append(f"keyword={','.join(sorted(keyword_hits))}")
    if preferred_hit:
        reason_bits.append("preferred")
    if task_hits:
        reason_bits.append(f"task={','.join(sorted(task_hits))}")
    return score, {"reason": "; ".join(reason_bits) or "fallback match"}


def select_agency_agents(
    *,
    question: str,
    required_capabilities: list[str] | tuple[str, ...] | None = None,
    preferred_agents: list[str] | tuple[str, ...] | None = None,
    capability_whitelist: list[str] | tuple[str, ...] | None = None,
    capability_blacklist: list[str] | tuple[str, ...] | None = None,
    task_type: str = "task",
    limit: int = 1,
) -> list[dict[str, Any]]:
    required = {item.strip().lower() for item in (required_capabilities or []) if item and item.strip()}
    preferred = {item.strip().lower() for item in (preferred_agents or []) if item and item.strip()}
    whitelist = {item.strip().lower() for item in (capability_whitelist or []) if item and item.strip()}
    blacklist = {item.strip().lower() for item in (capability_blacklist or []) if item and item.strip()}
    terms = _question_terms(question)

    scored: list[dict[str, Any]] = []
    for spec in list_agency_agents():
        spec_tags = set(spec.capability_tags)
        if blacklist and spec_tags & blacklist:
            continue
        if whitelist and not (spec_tags & whitelist):
            continue
        score, meta = _score_agent(
            spec,
            required_capabilities=required,
            preferred_agents=preferred,
            question_terms=terms,
            task_type=(task_type or "task").strip().lower(),
        )
        if score <= 0:
            continue
        scored.append(
            {
                "agent_id": spec.agent_id,
                "name": spec.name,
                "category": spec.category,
                "description": spec.description,
                "capability_tags": list(spec.capability_tags),
                "path": spec.path,
                "score": round(score, 3),
                **meta,
            }
        )

    if not scored:
        fallback = next((spec for spec in list_agency_agents() if spec.agent_id == "agents-orchestrator"), None)
        if fallback is None:
            fallback = next((spec for spec in list_agency_agents() if spec.category == "engineering"), None)
        if fallback is None:
            return []
        return [
            {
                "agent_id": fallback.agent_id,
                "name": fallback.name,
                "category": fallback.category,
                "description": fallback.description,
                "capability_tags": list(fallback.capability_tags),
                "path": fallback.path,
                "score": 0.1,
                "reason": "fallback",
            }
        ]

    scored.sort(key=lambda item: (-float(item["score"]), item["agent_id"]))
    return scored[: max(1, int(limit))]
