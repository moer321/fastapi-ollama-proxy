from fastapi import FastAPI

from routers.eval import router as eval_router
from routers.llm import router as llm_router
from routers.rag import router as rag_router
from routers.ui import router as ui_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="Ollama FastAPI Proxy",
        version="1.0.0",
        description="A thin authenticated FastAPI wrapper around a local Ollama service.",
    )
    app.include_router(ui_router)
    app.include_router(llm_router)
    app.include_router(rag_router)
    app.include_router(eval_router)
    return app
