# Project Structure

## Top Level

- `main.py`
  - Uvicorn entrypoint. Only exposes `app`.
- `app_factory.py`
  - FastAPI application assembly. Registers all routers.
- `core/`
  - Global configuration and authentication.
- `clients/`
  - External service clients. Currently only Ollama HTTP client.
- `schemas/`
  - Common non-RAG request schemas.
- `routers/`
  - FastAPI route layer.
- `rag/`
  - RAG, Agentic RAG, evaluation, retrieval, storage, and workflow modules.
- `templates/`
  - Frontend pages.
- `data/`
  - Uploaded documents, FAISS index, and evaluation datasets.

## Core Layer

- `core/config.py`
  - Reads environment variables such as `OLLAMA_BASE_URL`, `API_BEARER_TOKEN`, `REQUEST_TIMEOUT`.
- `core/auth.py`
  - Bearer token verification dependency.

## Client Layer

- `clients/ollama.py`
  - Encapsulates `GET` and `POST` calls to the local Ollama service.

## Router Layer

- `routers/ui.py`
  - `/panel`, `/kb`, `/guide`, `/logs/ollama`
- `routers/llm.py`
  - `/health`, `/api/llm/chat`, `/api/llm/generate`, `/api/llm/models`
- `routers/rag.py`
  - `/ask`, `/rag/*`, `/agent/rag`
- `routers/eval.py`
  - `/eval/datasets`, `/eval/run`

## Schema Layer

- `schemas/llm.py`
  - Generic chat and generate schemas.
- `rag/schemas/requests.py`
  - RAG and Agentic RAG request/response schemas.
- `rag/schemas/eval.py`
  - Evaluation request schema.

## RAG Package

### `rag/core/`

- shared runtime helpers
- conversation history handling
- trace/debug/cache helpers

### `rag/agents/`

- `planner.py`
  - query rewrite
- `answerer.py`
  - draft / revise answer
- `critic.py`
  - answer review

### `rag/retrieval/`

- `hybrid.py`
  - query cleaning, dense retrieval, lexical retrieval, hybrid merge, context building
- `reranker.py`
  - reranking logic

### `rag/storage/`

- `documents.py`
  - upload, list, preview, delete, deduplicate, rebuild index, FAISS loading

### `rag/workflows/`

- `rag.py`
  - plain RAG flow
- `agentic.py`
  - multi-step Agentic RAG flow
- `router.py`
  - task router for `chat / rag / agentic-rag`

### `rag/evaluation/`

- `runner.py`
  - dataset discovery and evaluation execution

## Compatibility Files

The following old files are intentionally kept as compatibility bridges so existing imports do not break immediately:

- `config.py`
- `auth.py`
- `ollama_client.py`
- `schemas_api.py`
- `rag/api_schemas_v4.py`
- `rag/store_v3.py`
- `rag/retriever_v4.py`
- `rag/rag_pipeline_v3.py`
- `rag/agentic_workflow_v3.py`
- `rag/task_router_v2.py`
- `rag/eval_runner.py`
- `rag/eval_schemas.py`

These compatibility files are now intended to stay as thin forwarding shells only.
Real implementations should live under the new package layout:

- `rag/core/`
- `rag/agents/`
- `rag/retrieval/`
- `rag/storage/`
- `rag/workflows/`
- `rag/evaluation/`
- `rag/schemas/`

New code should prefer the new package paths first.
