from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Form, UploadFile

from clients.ollama import post_to_ollama
from core.auth import verify_bearer_token
from rag.agents import list_agency_agents
from rag.schemas import (
    AgenticRagRequest,
    AutoAskRequest,
    GraphAgentAskRequest,
    MultiAgentAskRequest,
    MemoryClearRequest,
    RagAskRequest,
    RagRebuildRequest,
    RagRebuildResponse,
    RagSummaryRebuildRequest,
    RagUploadResponse,
)
from rag.core.conversation import normalize_history
from rag.memory import clear_memories, list_memories
from rag.storage import (
    deduplicate_documents,
    delete_document,
    get_document_detail,
    get_collection_summary_status,
    get_index_status,
    list_knowledge_bases,
    list_documents,
    rebuild_collection_summaries,
    rebuild_local_index,
    save_uploaded_document,
)
from rag.workflows import route_task, run_agentic_rag, run_graph_manager, run_multi_agent_rag, run_rag


router = APIRouter()


def build_chat_messages(
    *,
    question: str,
    history: list[Any] | None = None,
    system_prompt: str = "",
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    clean_system_prompt = system_prompt.strip()
    if clean_system_prompt:
        messages.append({"role": "system", "content": clean_system_prompt})

    for turn in normalize_history(history):
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append({"role": "user", "content": question.strip()})
    return messages


def run_chat_route(req: AutoAskRequest, router_result: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": req.model,
        "messages": build_chat_messages(
            question=req.question,
            history=req.history,
            system_prompt=req.system_prompt or "",
        ),
        "stream": False,
    }
    result = post_to_ollama("/api/chat", payload)
    answer = (
        str(result.get("message", {}).get("content", "")).strip()
        or str(result.get("response", "")).strip()
    )
    return {
        "mode": "chat",
        "question": req.question,
        "effective_question": req.question,
        "search_query": req.question,
        "answer": answer,
        "router": router_result,
        "message": result.get("message"),
        "response": result.get("response"),
        "raw_result": result,
    }


@router.get("/rag/documents/{doc_id}", dependencies=[Depends(verify_bearer_token)])
def rag_document_detail(doc_id: str) -> dict[str, Any]:
    return get_document_detail(doc_id)


@router.delete("/rag/documents/{doc_id}", dependencies=[Depends(verify_bearer_token)])
def rag_document_delete(doc_id: str) -> dict[str, Any]:
    return delete_document(doc_id)


@router.post("/rag/documents/deduplicate", dependencies=[Depends(verify_bearer_token)])
def rag_documents_deduplicate() -> dict[str, Any]:
    return deduplicate_documents()


@router.post(
    "/rag/upload",
    dependencies=[Depends(verify_bearer_token)],
    response_model=RagUploadResponse,
)
async def rag_upload(
    file: UploadFile = File(...),
    collection_id: str = Form("default"),
    collection_name: str = Form("default_knowledge_base"),
    category: str = Form("novel"),
    source_type: str = Form("text"),
) -> dict[str, Any]:
    return await save_uploaded_document(
        file,
        collection_id=collection_id,
        collection_name=collection_name,
        category=category,
        source_type=source_type,
    )


@router.get("/rag/documents", dependencies=[Depends(verify_bearer_token)])
def rag_documents() -> dict[str, Any]:
    return {"documents": list_documents()}


@router.get("/rag/collections", dependencies=[Depends(verify_bearer_token)])
def rag_collections(model: str = "") -> dict[str, Any]:
    collections = list_knowledge_bases(default_model=model)
    return {"count": len(collections), "collections": collections}


@router.get("/rag/summaries", dependencies=[Depends(verify_bearer_token)])
def rag_summaries(model: str = "", collection_id: str | None = None) -> dict[str, Any]:
    collections = get_collection_summary_status(default_model=model)
    if collection_id:
        collections = [item for item in collections if item.get("collection_id") == collection_id]
    return {
        "count": len(collections),
        "collection_id": collection_id,
        "collections": collections,
    }


@router.post("/rag/summaries/rebuild", dependencies=[Depends(verify_bearer_token)])
def rag_summaries_rebuild(req: RagSummaryRebuildRequest) -> dict[str, Any]:
    return rebuild_collection_summaries(
        collection_id=req.collection_id,
        default_model=req.model or "",
        force=req.force,
    )


@router.get("/agency-agents/list", dependencies=[Depends(verify_bearer_token)])
def agency_agents_list() -> dict[str, Any]:
    agents = list_agency_agents()
    return {
        "count": len(agents),
        "agents": [
            {
                "agent_id": item.agent_id,
                "name": item.name,
                "description": item.description,
                "path": item.path,
                "category": item.category,
                "capability_tags": list(item.capability_tags),
                "keywords": list(item.keywords),
            }
            for item in agents
        ],
    }


@router.post(
    "/rag/rebuild",
    dependencies=[Depends(verify_bearer_token)],
    response_model=RagRebuildResponse,
)
def rag_rebuild(req: RagRebuildRequest) -> dict[str, Any]:
    return rebuild_local_index(chunk_size=req.chunk_size, overlap=req.overlap)


@router.get("/rag/status", dependencies=[Depends(verify_bearer_token)])
def rag_status() -> dict[str, Any]:
    return get_index_status()


@router.post("/ask", dependencies=[Depends(verify_bearer_token)])
def auto_ask(req: AutoAskRequest) -> dict[str, Any]:
    router_result = route_task(req.question, req.history, default_model=req.model, collection_id=req.collection_id)
    route_name = router_result["route"]
    resolved_collection_id = router_result.get("collection_id") or req.collection_id

    if route_name == "chat":
        return run_chat_route(req, router_result)

    if route_name == "agentic-rag":
        result = run_agentic_rag(
            question=req.question,
            model=req.model,
            top_k=req.top_k,
            temperature=req.temperature,
            max_rounds=req.max_rounds,
            history=req.history,
            rewrite_model=req.rewrite_model or "",
            critic_model=req.critic_model or "",
            collection_id=resolved_collection_id,
        )
    else:
        result = run_rag(
            question=req.question,
            model=req.model,
            top_k=req.top_k,
            temperature=req.temperature,
            history=req.history,
            collection_id=resolved_collection_id,
        )

    result["mode"] = route_name
    result["router"] = router_result
    return result


@router.post("/rag/ask", dependencies=[Depends(verify_bearer_token)])
def rag_ask(req: RagAskRequest) -> dict[str, Any]:
    return run_rag(
        question=req.question,
        model=req.model,
        top_k=req.top_k,
        temperature=req.temperature,
        history=req.history,
        collection_id=req.collection_id,
    )


@router.post("/agent/rag", dependencies=[Depends(verify_bearer_token)])
def agentic_rag(req: AgenticRagRequest) -> dict[str, Any]:
    return run_agentic_rag(
        question=req.question,
        model=req.model,
        top_k=req.top_k,
        temperature=req.temperature,
        max_rounds=req.max_rounds,
        history=req.history,
        rewrite_model=req.rewrite_model or "",
        critic_model=req.critic_model or "",
        collection_id=req.collection_id,
    )


@router.post("/agent/multi", dependencies=[Depends(verify_bearer_token)])
def multi_agent_rag(req: MultiAgentAskRequest) -> dict[str, Any]:
    return run_multi_agent_rag(
        question=req.question,
        model=req.model,
        top_k=req.top_k,
        temperature=req.temperature,
        max_rounds=req.max_rounds,
        history=req.history,
        rewrite_model=req.rewrite_model or "",
        critic_model=req.critic_model or "",
        user_id=req.user_id,
        session_id=req.session_id,
        enable_memory=req.enable_memory,
        memory_limit=req.memory_limit,
        collection_id=req.collection_id,
    )


@router.post("/agent/graph", dependencies=[Depends(verify_bearer_token)])
def graph_agent(req: GraphAgentAskRequest) -> dict[str, Any]:
    return run_graph_manager(
        question=req.question,
        model=req.model,
        temperature=req.temperature,
        history=req.history,
        user_id=req.user_id,
        session_id=req.session_id,
        enable_memory=req.enable_memory,
        memory_limit=req.memory_limit,
        rewrite_model=req.rewrite_model or "",
        critic_model=req.critic_model or "",
        max_loops=req.max_loops,
        capability_whitelist=req.capability_whitelist,
        capability_blacklist=req.capability_blacklist,
    )


@router.get("/memory/list", dependencies=[Depends(verify_bearer_token)])
def memory_list(
    user_id: str | None = None,
    session_id: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    memories = list_memories(user_id=user_id, session_id=session_id, limit=limit)
    return {
        "count": len(memories),
        "memories": [item.model_dump(exclude={"embedding"}) for item in memories],
    }


@router.post("/memory/clear", dependencies=[Depends(verify_bearer_token)])
def memory_clear(req: MemoryClearRequest) -> dict[str, Any]:
    result = clear_memories(user_id=req.user_id, session_id=req.session_id)
    return {
        **result,
        "scope": {
            "user_id": req.user_id,
            "session_id": req.session_id,
        },
    }

