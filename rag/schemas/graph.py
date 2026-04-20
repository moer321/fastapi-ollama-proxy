from __future__ import annotations

from pydantic import BaseModel, Field

from rag.schemas.requests import ConversationTurn


class GraphAgentAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="current user question")
    model: str = Field(..., description="main answer model")
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    history: list[ConversationTurn] = Field(default_factory=list, description="recent conversation history")
    user_id: str = Field(default="anonymous", min_length=1, description="user id for long-term memory")
    session_id: str = Field(default="default", min_length=1, description="session id for memory isolation")
    enable_memory: bool = Field(default=True, description="whether to search and write long-term memory")
    memory_limit: int = Field(default=5, ge=1, le=20, description="maximum number of related memory records")
    rewrite_model: str | None = Field(default=None, description="optional fast model used by planner")
    critic_model: str | None = Field(default=None, description="optional override model for answer review")
    max_loops: int = Field(default=1, ge=0, le=3, description="maximum critic-triggered replanning loops")
    capability_whitelist: list[str] = Field(default_factory=list, description="capability tags the planner should prefer")
    capability_blacklist: list[str] = Field(default_factory=list, description="capability tags the planner must avoid")
