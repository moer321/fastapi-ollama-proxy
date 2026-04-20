from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


_CATEGORY_TAGS: dict[str, set[str]] = {
    "academic": {"research", "analysis", "knowledge"},
    "design": {"design", "ux", "ui", "visual"},
    "engineering": {"engineering", "implementation", "software"},
    "finance": {"finance", "analysis", "operations"},
    "game-development": {"game", "interactive", "implementation"},
    "hr": {"people", "recruiting", "operations"},
    "legal": {"legal", "policy", "compliance"},
    "marketing": {"marketing", "growth", "content"},
    "paid-media": {"marketing", "ads", "performance"},
    "product": {"product", "prioritization", "discovery"},
    "project-management": {"project", "coordination", "operations"},
    "sales": {"sales", "communication", "strategy"},
    "spatial-computing": {"spatial", "xr", "graphics"},
    "specialized": {"specialized", "domain", "operations"},
    "strategy": {"strategy", "planning", "coordination"},
    "supply-chain": {"operations", "logistics", "planning"},
    "support": {"support", "operations", "analysis"},
    "testing": {"testing", "qa", "review"},
}

_STOPWORDS = {
    "academic",
    "accounts",
    "agent",
    "agents",
    "architect",
    "builder",
    "chain",
    "code",
    "computing",
    "data",
    "design",
    "developer",
    "development",
    "engineering",
    "finance",
    "game",
    "hr",
    "legal",
    "management",
    "marketing",
    "media",
    "paid",
    "product",
    "project",
    "sales",
    "software",
    "specialized",
    "spatial",
    "strategy",
    "support",
    "supply",
    "system",
    "systems",
    "technical",
    "testing",
    "workflow",
}

_TOKEN_TAGS: dict[str, set[str]] = {
    "api": {"api", "backend"},
    "architect": {"architecture", "planning"},
    "architecture": {"architecture", "planning"},
    "audit": {"review", "compliance"},
    "auditor": {"review", "compliance"},
    "automation": {"automation", "operations"},
    "backend": {"backend", "api", "database"},
    "brand": {"brand", "design"},
    "content": {"content", "writing"},
    "critic": {"review", "quality"},
    "database": {"database", "backend"},
    "designer": {"design", "ux", "ui"},
    "devops": {"devops", "deployment", "operations"},
    "engineer": {"implementation", "technical"},
    "frontend": {"frontend", "ui", "web"},
    "growth": {"growth", "marketing"},
    "incident": {"operations", "reliability"},
    "integration": {"integration", "api"},
    "manager": {"management", "coordination"},
    "marketing": {"marketing", "content"},
    "memory": {"memory", "context"},
    "mobile": {"mobile", "app"},
    "optimizer": {"optimization", "analysis"},
    "orchestrator": {"coordination", "routing", "planning"},
    "planner": {"planning", "routing"},
    "policy": {"policy", "writing"},
    "product": {"product", "discovery"},
    "prompt": {"prompting", "llm"},
    "qa": {"qa", "testing", "review"},
    "researcher": {"research", "analysis"},
    "review": {"review", "quality"},
    "reviewer": {"review", "quality"},
    "sales": {"sales", "communication"},
    "search": {"search", "retrieval"},
    "security": {"security", "review"},
    "seo": {"seo", "marketing"},
    "strategist": {"strategy", "planning"},
    "tester": {"testing", "qa", "review"},
    "ux": {"ux", "design"},
    "writer": {"writing", "documentation"},
}

_QUESTION_HINTS: dict[str, set[str]] = {
    "api": {"api", "backend"},
    "backend": {"backend", "api"},
    "code review": {"review", "quality"},
    "database": {"database", "backend"},
    "deploy": {"deployment", "devops", "operations"},
    "frontend": {"frontend", "ui", "web"},
    "memory": {"memory", "context"},
    "rag": {"retrieval", "search"},
    "review": {"review", "quality"},
    "route": {"routing", "planning"},
    "security": {"security", "review"},
    "test": {"testing", "qa"},
}


@dataclass(frozen=True)
class AgencyAgentSpec:
    agent_id: str
    name: str
    description: str
    path: str
    category: str
    capability_tags: tuple[str, ...]
    keywords: tuple[str, ...]


def _agency_root() -> Path:
    return Path(__file__).resolve().parents[2] / "agency-agents"


def _split_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    text = raw_text.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    frontmatter_block = parts[1]
    body = parts[2].lstrip("\r\n")
    metadata: dict[str, str] = {}
    for line in frontmatter_block.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip().lower()] = value.strip()
    return metadata, body


def _tokenize_path(stem: str) -> list[str]:
    return [token for token in re.split(r"[^a-z0-9]+", stem.lower()) if token]


def _keyword_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z][a-z0-9_-]{1,}", text.lower())}


def _build_tags(category: str, stem_tokens: list[str], description: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    tags = set(_CATEGORY_TAGS.get(category, set()))
    keywords = set(stem_tokens)
    keywords.update(_keyword_tokens(description))

    for token in stem_tokens:
        if token not in _STOPWORDS:
            tags.add(token)
        tags.update(_TOKEN_TAGS.get(token, set()))

    for phrase, phrase_tags in _QUESTION_HINTS.items():
        if phrase in description.lower():
            tags.update(phrase_tags)

    clean_tags = tuple(sorted(tag for tag in tags if tag))
    clean_keywords = tuple(sorted(keyword for keyword in keywords if keyword and keyword not in _STOPWORDS))
    return clean_tags, clean_keywords


def _build_agent_spec(path: Path, root: Path) -> AgencyAgentSpec:
    raw_text = path.read_text(encoding="utf-8")
    metadata, body = _split_frontmatter(raw_text)
    rel_path = path.relative_to(root).as_posix()
    stem = path.stem.lower()
    stem_tokens = _tokenize_path(stem)
    category = path.parent.relative_to(root).parts[0] if path.parent != root else "root"
    agent_id = stem
    name = metadata.get("name", stem.replace("-", " ").title()).strip() or stem
    description = metadata.get("description", "").strip()
    if not description:
        first_heading = next((line.strip("# ").strip() for line in body.splitlines() if line.strip().startswith("#")), "")
        description = first_heading or f"Prompt file for {agent_id}"
    capability_tags, keywords = _build_tags(category, stem_tokens, description)
    return AgencyAgentSpec(
        agent_id=agent_id,
        name=name,
        description=description,
        path=rel_path,
        category=category,
        capability_tags=capability_tags,
        keywords=keywords,
    )


@lru_cache(maxsize=1)
def load_agency_registry() -> dict[str, AgencyAgentSpec]:
    root = _agency_root()
    registry: dict[str, AgencyAgentSpec] = {}
    for path in sorted(root.rglob("*.md")):
        if path.name.upper() in {"README.md", "AGENT-LIST.md", "CATALOG.md", "CONTRIBUTING.md", "UPSTREAM.md", "EXECUTIVE-BRIEF.md", "QUICKSTART.md"}:
            continue
        if ".github" in path.parts or "examples" in path.parts or "integrations" in path.parts:
            continue
        spec = _build_agent_spec(path, root)
        registry[spec.agent_id] = spec
    return registry


def get_agency_agent(agent_id: str) -> AgencyAgentSpec | None:
    return load_agency_registry().get((agent_id or "").strip().lower())


def get_agency_prompt_path(agent_id: str) -> Path:
    spec = get_agency_agent(agent_id)
    if spec is None:
        raise KeyError(f"Unknown agency agent: {agent_id}")
    return _agency_root() / Path(spec.path)


def list_agency_agents() -> list[AgencyAgentSpec]:
    return list(load_agency_registry().values())

