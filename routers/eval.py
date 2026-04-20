from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from core.auth import verify_bearer_token
from rag.evaluation import list_eval_datasets, run_dataset_eval
from rag.schemas import EvalRunRequest


router = APIRouter()


@router.get("/eval/datasets", dependencies=[Depends(verify_bearer_token)])
def eval_datasets() -> dict[str, Any]:
    return {"datasets": list_eval_datasets()}


@router.post("/eval/run", dependencies=[Depends(verify_bearer_token)])
def eval_run(req: EvalRunRequest) -> dict[str, Any]:
    try:
        return run_dataset_eval(
            dataset=req.dataset,
            split=req.split,
            model=req.model,
            limit=req.limit,
            temperature=req.temperature,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
