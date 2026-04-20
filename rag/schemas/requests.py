from pydantic import BaseModel, Field


class ConversationTurn(BaseModel):
    role: str = Field(..., description="history message role, supports user / assistant")
    content: str = Field(..., min_length=1, description="history message content")


class RagRebuildRequest(BaseModel):
    chunk_size: int = Field(default=500, ge=100, le=4000)
    overlap: int = Field(default=80, ge=0, le=1000)


class RagSummaryRebuildRequest(BaseModel):
    collection_id: str | None = Field(default=None, description="optional target collection id")
    model: str | None = Field(default=None, description="optional summary model override")
    force: bool = Field(default=True, description="whether to force regeneration even when summaries exist")


class RagUploadResponse(BaseModel):
    filename: str
    doc_id: str
    saved_path: str
    char_count: int
    deduplicated: bool = False
    duplicate_of: str | None = None
    collection_id: str | None = None
    collection_name: str | None = None
    category: str | None = None
    source_type: str | None = None


class RagRebuildResponse(BaseModel):
    documents: int
    chunks: int
    indexed_documents: int
    duplicate_documents: int
    chunk_size: int
    overlap: int
    index_path: str
    embedding_model: str


class RagAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="current user question")
    model: str = Field(..., description="chat model name")
    top_k: int = Field(default=4, ge=1, le=12)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    history: list[ConversationTurn] = Field(default_factory=list, description="recent conversation history")
    collection_id: str | None = Field(default=None, description="optional knowledge-base collection id")


class AgenticRagRequest(BaseModel):
    question: str = Field(..., min_length=1, description="current user question")
    model: str = Field(..., description="main model used for answer generation")
    top_k: int = Field(default=4, ge=1, le=12)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_rounds: int = Field(default=2, ge=1, le=3)
    rewrite_model: str | None = Field(default=None, description="optional override model for query rewrite")
    critic_model: str | None = Field(default=None, description="optional override model for answer review")
    history: list[ConversationTurn] = Field(default_factory=list, description="recent conversation history")
    collection_id: str | None = Field(default=None, description="optional knowledge-base collection id")


class AutoAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="current user question")
    model: str = Field(..., description="main answer model")
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    num_predict: int = Field(default=512, ge=1, le=8192)
    repeat_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    top_k: int = Field(default=4, ge=1, le=12)
    max_rounds: int = Field(default=2, ge=1, le=3)
    system_prompt: str | None = Field(default=None, description="system prompt used when routed to chat")
    rewrite_model: str | None = Field(default=None, description="optional override model for query rewrite")
    critic_model: str | None = Field(default=None, description="optional override model for answer review")
    history: list[ConversationTurn] = Field(default_factory=list, description="recent conversation history")
    collection_id: str | None = Field(default=None, description="optional knowledge-base collection id")


class MultiAgentAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="current user question")
    model: str = Field(..., description="main answer model")
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    top_k: int = Field(default=4, ge=1, le=12)
    max_rounds: int = Field(default=2, ge=1, le=3)
    rewrite_model: str | None = Field(default=None, description="optional override model for query rewrite")
    critic_model: str | None = Field(default=None, description="optional override model for answer review")
    history: list[ConversationTurn] = Field(default_factory=list, description="recent conversation history")
    user_id: str = Field(default="anonymous", min_length=1, description="user id for long-term memory")
    session_id: str = Field(default="default", min_length=1, description="session id for memory isolation")
    enable_memory: bool = Field(default=True, description="whether to search and write long-term memory")
    memory_limit: int = Field(default=5, ge=1, le=20, description="maximum number of related memory records")
    collection_id: str | None = Field(default=None, description="optional knowledge-base collection id")


class MemoryClearRequest(BaseModel):
    user_id: str | None = Field(default=None, description="clear memories for a specific user")
    session_id: str | None = Field(default=None, description="clear memories for a specific session")
